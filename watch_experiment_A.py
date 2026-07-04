"""Watch one controller of Experiment A live in MuJoCo's interactive viewer.

Usage (macOS requires the special mjpython launcher for the GUI):
    /opt/anaconda3/bin/mjpython watch_experiment_A.py RA
    /opt/anaconda3/bin/mjpython watch_experiment_A.py IMP 0.5   # half speed
    /opt/anaconda3/bin/mjpython watch_experiment_A.py MG 2.0    # double speed
"""
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer

sys.path.insert(0, "src")

from run_experiment_A import (
    MODEL_PATH, START, TARGET, OBSTACLE_CENTER, OBSTACLE_RADIUS,
    WORKSPACE_RADIUS, BASE_POSITION, T_REACH, T_PAUSE, T_RETURN,
    CONTROL_DECIMATION, active_goal,
)
from robot_interface import PandaOSC
from trajectory import WaypointPath, build_nominal_path
from human_model import solve_standalone_human_gain, ScriptedHuman
from controller import (
    RoleArbitrationController, MI, CI, KI_RA_MG, KI_IMP, QHH, RH,
    impedance_acceleration,
)
from dynamics import build_state_space


def main():
    mode = sys.argv[1].upper() if len(sys.argv) > 1 else "RA"
    assert mode in ("RA", "IMP", "MG"), "mode must be RA, IMP, or MG"
    speed = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0

    robot = PandaOSC(MODEL_PATH)
    nominal_path = build_nominal_path(
        START, TARGET, OBSTACLE_CENTER, OBSTACLE_RADIUS,
        t_reach=T_REACH, t_pause=T_PAUSE, t_return=T_RETURN,
    )
    duration = nominal_path.duration
    dt = robot.model.opt.timestep

    A, Bh, _ = build_state_space(MI, CI, KI_RA_MG)
    Kh_true = solve_standalone_human_gain(A, Bh, QHH, RH)
    hidden_path = WaypointPath([
        (0.0, START), (T_REACH, TARGET), (T_REACH + T_PAUSE, TARGET),
        (T_REACH + T_PAUSE + T_RETURN, START),
    ])
    human = ScriptedHuman(Kh_true, hidden_path)

    ra_controller = None
    if mode == "RA":
        ra_controller = RoleArbitrationController(initial_human_estimate=START.copy())

    Ki = KI_IMP if mode == "IMP" else KI_RA_MG
    ur = np.zeros(3)
    xddot_cmd = np.zeros(3)

    n_steps = int(round(duration / dt))
    print(f"Watching controller: {mode}  (duration {duration:.1f}s, playback speed {speed}x)")
    print("Close the viewer window to stop early.")

    with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
        start_wall = time.time()
        for step in range(n_steps):
            if not viewer.is_running():
                break
            t = step * dt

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

            tau, _ = robot.compute_torque(xddot_cmd)
            robot.step(tau)
            viewer.sync()

            target_wall_time = start_wall + t / speed
            sleep_time = target_wall_time - time.time()
            if sleep_time > 0:
                time.sleep(sleep_time)

    print("Done.")


if __name__ == "__main__":
    main()
