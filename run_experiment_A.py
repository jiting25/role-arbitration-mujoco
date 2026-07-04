"""Reproduction of Experiment A from Franceschi, Pedrocchi & Beschi,
"Human-Robot Role Arbitration via Differential Game Theory" (IEEE TASE 2024):
the human leads the robot toward a target but does not know about an
obstacle placed mid-path; the robot knows the obstacle and, depending on
the controller, helps (or fails to help) avoid it.

Three controllers are compared (Remark 3 of the paper):
  RA  - Role Arbitration via differential game theory (this paper's method)
  IMP - standard Cartesian impedance control
  MG  - manual guidance (pure admittance, no restoring stiffness)
"""
import os
import shutil
import subprocess
import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

sys.path.insert(0, "src")

from robot_interface import PandaOSC
from trajectory import WaypointPath, build_nominal_path
from human_model import solve_standalone_human_gain, ScriptedHuman
from controller import (
    RoleArbitrationController, MI, CI, KI_RA_MG, KI_IMP, QHH, RH,
    impedance_acceleration,
)
from dynamics import build_state_space
import metrics

MODEL_PATH = "models/panda_scene.xml"
START = np.array([0.5, -0.3, 0.5])
TARGET = np.array([0.5, 0.3, 0.5])
OBSTACLE_CENTER = np.array([0.5, 0.0, 0.5])
OBSTACLE_RADIUS = 0.06
WORKSPACE_RADIUS = 0.95  # generous margin so Experiment A's arbitration signal is
                          # driven by obstacle/target proximity, not workspace limits
                          # (workspace-limit stress-testing is Experiment B, out of scope here)
BASE_POSITION = np.array([0.0, 0.0, 0.0])

T_REACH = 3.0
T_PAUSE = 0.5
T_RETURN = 3.0
CONTROL_DECIMATION = 5  # control/game update at physics_rate / this (100 Hz at dt=0.002)

VIDEO_FPS = 30
FRAMES_DIR = "results/_frames"
VIDEOS_DIR = "results/videos"


def active_goal(t):
    return TARGET if t < (T_REACH + T_PAUSE) else START


def run_trial(mode: str, human: ScriptedHuman, record: bool = False):
    robot = PandaOSC(MODEL_PATH)
    nominal_path = build_nominal_path(
        START, TARGET, OBSTACLE_CENTER, OBSTACLE_RADIUS,
        t_reach=T_REACH, t_pause=T_PAUSE, t_return=T_RETURN,
    )
    duration = nominal_path.duration

    ra_controller = None
    if mode == "RA":
        ra_controller = RoleArbitrationController(initial_human_estimate=START.copy())

    log = metrics.TrialLog()

    Ki = KI_IMP if mode == "IMP" else KI_RA_MG
    ur = np.zeros(3)
    alpha = None
    step = 0

    frame_dir = None
    frame_skip = 0
    frame_count = 0
    if record:
        frame_dir = os.path.join(FRAMES_DIR, mode)
        if os.path.isdir(frame_dir):
            shutil.rmtree(frame_dir)
        os.makedirs(frame_dir, exist_ok=True)
        frame_skip = max(1, round(1.0 / (VIDEO_FPS * robot.model.opt.timestep)))

    n_steps = int(round(duration / robot.model.opt.timestep))
    for step in range(n_steps):
        t = step * robot.model.opt.timestep

        if step % CONTROL_DECIMATION == 0:
            Jp = robot.ee_jacobian_pos()
            pos = robot.ee_position()
            vel = Jp @ robot.data.qvel
            z = np.concatenate([pos, vel])

            uh = human.force(z, t)

            do = np.linalg.norm(pos - OBSTACLE_CENTER) - OBSTACLE_RADIUS
            dws = WORKSPACE_RADIUS - np.linalg.norm(pos - BASE_POSITION)
            dtrg = np.linalg.norm(pos - active_goal(t))
            mu = robot.manipulability(Jp)

            if mode == "RA":
                zref_r = np.concatenate(nominal_path.state(t))
                ur, alpha = ra_controller.compute_ur(z, zref_r, uh, mu, do, dws, dtrg)
            else:
                ur = np.zeros(3)

            x0, v0 = nominal_path.state(t)
            xddot_cmd = impedance_acceleration(MI, CI, Ki, pos, vel, x0, v0, uh, ur)

            log.add(t, pos, uh, alpha)

        tau, _ = robot.compute_torque(xddot_cmd)
        robot.step(tau)

        if record and step % frame_skip == 0:
            frame = robot.render_frame()
            img = Image.fromarray(frame)
            draw = ImageDraw.Draw(img)
            draw.rectangle([(0, 0), (70, 26)], fill=(0, 0, 0))
            draw.text((6, 5), mode, fill=(255, 255, 255))
            img.save(os.path.join(frame_dir, f"frame_{frame_count:05d}.png"))
            frame_count += 1

    video_path = None
    if record:
        video_path = encode_video(frame_dir, mode)

    return log, nominal_path, video_path


def encode_video(frame_dir, mode):
    os.makedirs(VIDEOS_DIR, exist_ok=True)
    output_path = os.path.join(VIDEOS_DIR, f"{mode}.mp4")
    cmd = [
        "ffmpeg", "-y", "-framerate", str(VIDEO_FPS),
        "-i", os.path.join(frame_dir, "frame_%05d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        output_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return output_path


def summarize(name, log):
    t, pos, force, alpha = log.as_arrays()
    F = metrics.interaction_force_index(force)
    C = metrics.collision_percentage(pos, OBSTACLE_CENTER, OBSTACLE_RADIUS)
    WS = metrics.workspace_violation_percentage(pos, BASE_POSITION, WORKSPACE_RADIUS)
    idx_reach = np.argmin(np.abs(t - T_REACH))
    reach_err = metrics.target_reach_error(pos[idx_reach], TARGET)
    print(f"{name:5s}  F={F:6.2f} N   collision%={C:5.1f}   ws_violation%={WS:5.1f}   "
          f"target_reach_err={reach_err*1000:6.2f} mm")
    return dict(name=name, F=F, C=C, WS=WS, reach_err=reach_err)


def main():
    A, Bh, _ = build_state_space(MI, CI, KI_RA_MG)
    Kh_true = solve_standalone_human_gain(A, Bh, QHH, RH)
    hidden_path = WaypointPath([
        (0.0, START), (T_REACH, TARGET), (T_REACH + T_PAUSE, TARGET),
        (T_REACH + T_PAUSE + T_RETURN, START),
    ])
    human = ScriptedHuman(Kh_true, hidden_path)

    record = "--novideo" not in sys.argv

    results = {}
    logs = {}
    nominal = None
    video_paths = {}
    print("Running Experiment A (obstacle unknown to the human)...")
    for mode in ["RA", "IMP", "MG"]:
        log, nominal_path, video_path = run_trial(mode, human, record=record)
        logs[mode] = log
        nominal = nominal_path
        video_paths[mode] = video_path
        results[mode] = summarize(mode, log)

    make_plots(logs, nominal, results)

    if record:
        combined = make_side_by_side_video(video_paths)
        shutil.rmtree(FRAMES_DIR, ignore_errors=True)
        print(f"Saved per-controller videos in {VIDEOS_DIR}/ and combined comparison video: {combined}")


def make_side_by_side_video(video_paths):
    """Stack RA | IMP | MG videos horizontally into one shareable comparison
    video (labels are already burned into each frame in run_trial)."""
    output_path = os.path.join(VIDEOS_DIR, "comparison_side_by_side.mp4")
    modes = ["RA", "IMP", "MG"]
    inputs = []
    for m in modes:
        inputs += ["-i", video_paths[m]]

    filter_complex = "".join(f"[{i}:v]" for i in range(len(modes))) + f"hstack=inputs={len(modes)}[out]"

    cmd = [
        "ffmpeg", "-y", *inputs,
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        output_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return output_path


def make_plots(logs, nominal_path, results):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    # --- Fig 9 style: Y-Z trajectories + obstacle + nominal path ---
    ax = axes[0, 0]
    ts = np.linspace(0, nominal_path.duration, 400)
    nom_pos = np.array([nominal_path.position(tt) for tt in ts])
    ax.plot(nom_pos[:, 1], nom_pos[:, 2], "k--", label="nominal (robot-known) path")
    colors = {"RA": "tab:blue", "IMP": "tab:green", "MG": "tab:red"}
    for mode, log in logs.items():
        _, pos, _, _ = log.as_arrays()
        ax.plot(pos[:, 1], pos[:, 2], color=colors[mode], label=mode)
    theta = np.linspace(0, 2 * np.pi, 100)
    ax.plot(OBSTACLE_CENTER[1] + OBSTACLE_RADIUS * np.cos(theta),
            OBSTACLE_CENTER[2] + OBSTACLE_RADIUS * np.sin(theta), "orange", label="obstacle")
    ax.set_xlabel("y [m]"); ax.set_ylabel("z [m]")
    ax.set_title("End-effector trajectory (Fig. 9 style)")
    ax.legend(fontsize=8); ax.axis("equal")

    # --- alpha(t) for RA ---
    ax = axes[0, 1]
    t, _, _, alpha = logs["RA"].as_arrays()
    ax.plot(t, alpha, color="tab:blue")
    ax.axhline(0.5, color="gray", linestyle=":", label="alpha_th")
    ax.set_xlabel("time [s]"); ax.set_ylabel("alpha")
    ax.set_title("RA arbitration weight (Fig. 10a style)")
    ax.legend(fontsize=8)

    # --- Force comparison ---
    ax = axes[1, 0]
    modes = list(logs.keys())
    ax.bar(modes, [results[m]["F"] for m in modes],
           color=[colors[m] for m in modes])
    ax.set_ylabel("interaction force index F [N]")
    ax.set_title("Human effort (Fig. 15 style)")

    # --- Collision % and target reach error ---
    ax = axes[1, 1]
    x = np.arange(len(modes))
    width = 0.35
    ax.bar(x - width/2, [results[m]["C"] for m in modes], width, label="collision %")
    ax2 = ax.twinx()
    ax2.bar(x + width/2, [results[m]["reach_err"]*1000 for m in modes], width,
            color="gray", label="target reach err [mm]")
    ax.set_xticks(x); ax.set_xticklabels(modes)
    ax.set_ylabel("collision %")
    ax2.set_ylabel("target reach error [mm]")
    ax.set_title("Collision avoidance & precision (Fig. 10b/16 style)")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig("results/experiment_A_comparison.png", dpi=150)
    print("Saved results/experiment_A_comparison.png")


if __name__ == "__main__":
    main()
