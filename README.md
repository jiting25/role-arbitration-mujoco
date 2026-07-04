# Human-Robot Role Arbitration (MuJoCo reproduction)

A MuJoCo reproduction of **Experiment A** from:

> P. Franceschi, N. Pedrocchi and M. Beschi, "Human-Robot Role Arbitration via
> Differential Game Theory," *IEEE Transactions on Automation Science and
> Engineering*, 2024. doi: 10.1109/TASE.2023.3320708

A scripted "human" (unaware of an obstacle placed mid-path) leads a simulated
Franka Emika Panda arm toward a target. Three controllers are compared:

- **RA** - Role Arbitration via differential game theory (the paper's method): a
  fuzzy-logic law switches between a cooperative and a non-cooperative
  differential game to decide how much authority the robot takes.
- **IMP** - standard Cartesian impedance control (fixed stiffness toward a
  precomputed nominal path).
- **MG** - manual guidance (pure admittance, no restoring stiffness).

**Result:** RA and IMP both avoid the obstacle the human does not know about
(0% collision); MG collides (~2%). RA/IMP also return to the target more
precisely than MG - matching the paper's own experimental finding.

This is a partial, independently-approximated reproduction: it covers only
Experiment A (not B/C from the paper), uses a scripted rather than a real
human, and several parameters not published in the paper (fuzzy membership
breakpoints, the human-reference-estimator gain, opponent-effort cross-weight
matrices) are reasonable approximations documented inline in the code.

## Setup

Requires Python 3 with:
```
mujoco numpy scipy matplotlib pillow
```
Video export additionally requires the `ffmpeg` binary on your `PATH` (e.g.
`brew install ffmpeg` on macOS).

```bash
pip install mujoco numpy scipy matplotlib pillow
```

The Franka Emika Panda model (`models/mujoco_menagerie/`) is vendored in this
repo already (from Google DeepMind's
[mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie),
Apache-2.0 licensed) - no separate download needed.

## Running it

**Run all three controllers, produce the comparison plot + shareable videos:**
```bash
python3 run_experiment_A.py
```
Outputs:
- `results/experiment_A_comparison.png` - trajectories, arbitration weight
  alpha(t), interaction force, collision/precision comparison.
- `results/videos/{RA,IMP,MG}.mp4` - individual rendered runs.
- `results/videos/comparison_side_by_side.mp4` - all three side by side.

Add `--novideo` to skip rendering and just produce the plot (faster).

**Watch a controller live in MuJoCo's interactive viewer:**
```bash
# macOS requires mjpython (ships with the mujoco pip package) for the GUI:
mjpython watch_experiment_A.py RA        # or IMP, or MG
mjpython watch_experiment_A.py MG 0.5    # half speed, easier to see the collision
```
(On Linux, plain `python3 watch_experiment_A.py RA` works.)

## Project layout

- `src/dynamics.py`, `src/riccati.py` - the Cartesian impedance state-space
  model and the cooperative/non-cooperative differential game solvers.
- `src/fuzzy_arbitration.py` - the fuzzy role-arbitration law.
- `src/human_model.py` - the scripted human player and the robot-side online
  human-reference estimator.
- `src/trajectory.py` - minimum-jerk waypoint paths (incl. the robot's
  obstacle-aware nominal plan).
- `src/robot_interface.py` - MuJoCo Panda wrapper with an operational-space
  controller (Khatib OSC) and offscreen rendering.
- `src/controller.py`, `src/metrics.py` - the three controllers and the
  paper's evaluation indices.
- `run_experiment_A.py` / `watch_experiment_A.py` - entry points.
