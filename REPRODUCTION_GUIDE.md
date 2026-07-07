# Reproduction Guide: Human-Robot Role Arbitration via Differential Game Theory

This is a complete, step-by-step walkthrough of how this project was built, in the
exact order it was built, with every file's full contents and the reasoning behind
each decision. Follow it top to bottom in a fresh empty directory and you will end
up with the same working project. Each part ends with a **verification step** -
run it before moving to the next part. This mirrors how the project was actually
built: bottom-up, testing each layer alone before connecting it to anything else.

**Paper being reproduced:** P. Franceschi, N. Pedrocchi, M. Beschi, "Human-Robot
Role Arbitration via Differential Game Theory," IEEE Transactions on Automation
Science and Engineering, 2024 (doi: 10.1109/TASE.2023.3320708). Only **Experiment
A** (obstacle unknown to the human) is reproduced.

## Prerequisites

- macOS or Linux, Python 3.10+
- `git`
- A C/C++ toolchain isn't needed - everything here is pure Python + MuJoCo's
  precompiled bindings.

```bash
pip install mujoco numpy scipy matplotlib pillow
```
For video export later you'll also need the `ffmpeg` binary on your `PATH`:
```bash
brew install ffmpeg        # macOS
# or: sudo apt install ffmpeg   # Linux
```

Create the project folder and the layout we'll fill in:
```bash
mkdir -p "my-role-arbitration-repro"/{models,src,results}
cd "my-role-arbitration-repro"
git init
```

---

## Part A: Get a robot model

We don't hand-build robot geometry/mass properties - we pull the official Franka
Emika Panda description from Google DeepMind's public model zoo. A **sparse
checkout** grabs only the one robot we need instead of the whole multi-robot repo:

```bash
cd models
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
cd mujoco_menagerie
git sparse-checkout set franka_emika_panda
cd ../..
```

You now have `models/mujoco_menagerie/franka_emika_panda/panda_nohand.xml` - a
7-joint arm (no gripper) with correct link meshes, masses, and joint limits.

**Verify:**
```bash
python3 -c "
import mujoco
m = mujoco.MjModel.from_xml_path('models/mujoco_menagerie/franka_emika_panda/panda_nohand.xml')
print('nq', m.nq, 'nv', m.nv, 'nu', m.nu)   # expect: 7 7 7
"
```

---

## Part B: Build a custom scene with torque control

The stock file uses **position-servo actuators** (`<general>` elements with
built-in PD gains) - each joint just goes where told, rigidly. We need raw
**torque** control instead, since the whole point of impedance control is that
*we* compute the exact force, not a black-box position servo. We also need an
obstacle and start/target markers for the experiment.

Create `models/panda_scene.xml` by starting from a copy of
`panda_nohand.xml` and making these changes:

1. Fix `compiler meshdir` to point at the vendored assets folder:
   `mujoco_menagerie/franka_emika_panda/assets` (since our new file lives one
   directory up from the original).
2. Replace every `<general class="panda" name="actuatorN" ... gainprm=...
   biasprm=...>` actuator with a plain `<motor class="panda" name="actuatorN"
   joint="jointN" forcerange="..."/>` (same force ranges as the original: ±87 Nm
   for joints 1-4, ±12 Nm for joints 5-7).
3. Add to `<worldbody>`: a light, a floor plane, a look-at camera, and three
   extra bodies - the obstacle (an orange sphere, `contype="0" conaffinity="0"`
   so it doesn't physically collide with anything, since in the paper it's
   just a tracked position, not a solid object) and two `mocap="true"` marker
   spheres for the start/target positions (green/red, purely visual).
4. Keep the `<keyframe name="home" .../>` but simplify its `ctrl` values to
   zero (torque actuators command force directly, not target angles).

The full file (238 lines with the mesh/body boilerplate copied from
`panda_nohand.xml`) is in this repo at `models/panda_scene.xml` - open it
side-by-side while you build your own copy; the parts worth typing by hand
(rather than copy-pasting mesh names) are the `<worldbody>` additions and the
`<actuator>` block:

```xml
<worldbody>
  <light pos="0 0 3" dir="0 0 -1" directional="true"/>
  <geom name="floor" type="plane" size="0 0 0.05" material="groundplane"/>
  <camera name="side" pos="1.5 -1.3 1.35" mode="targetbody" target="obstacle"/>

  <!-- ... paste the panda_nohand.xml body tree (link0 through attachment) here ... -->

  <body name="obstacle" pos="0.5 0.0 0.5">
    <geom name="obstacle_geom" type="sphere" size="0.06" rgba="0.9 0.6 0.1 0.6"
          contype="0" conaffinity="0"/>
  </body>
  <body name="start_marker" pos="0.5 -0.3 0.5" mocap="true">
    <geom type="sphere" size="0.015" rgba="0.1 0.8 0.1 0.8" contype="0" conaffinity="0"/>
  </body>
  <body name="target_marker" pos="0.5 0.3 0.5" mocap="true">
    <geom type="sphere" size="0.015" rgba="0.8 0.1 0.1 0.8" contype="0" conaffinity="0"/>
  </body>
</worldbody>

<actuator>
  <motor class="panda" name="actuator1" joint="joint1" forcerange="-87 87"/>
  <motor class="panda" name="actuator2" joint="joint2" forcerange="-87 87"/>
  <motor class="panda" name="actuator3" joint="joint3" forcerange="-87 87"/>
  <motor class="panda" name="actuator4" joint="joint4" forcerange="-87 87"/>
  <motor class="panda" name="actuator5" joint="joint5" forcerange="-12 12"/>
  <motor class="panda" name="actuator6" joint="joint6" forcerange="-12 12"/>
  <motor class="panda" name="actuator7" joint="joint7" forcerange="-12 12"/>
</actuator>

<keyframe>
  <key name="home" qpos="0 0 0 -1.57079 0 1.57079 -0.7853" ctrl="0 0 0 0 0 0 0"/>
</keyframe>
```

Also add a checkered floor material and skybox to the `<asset>` block (purely
cosmetic, makes the viewer/renders look nicer):
```xml
<texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
<texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
  markrgb="0.8 0.8 0.8" width="300" height="300"/>
<material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
```

**Verify:**
```bash
python3 -c "
import mujoco
m = mujoco.MjModel.from_xml_path('models/panda_scene.xml')
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
mujoco.mj_forward(m, d)
site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'attachment_site')
print('end-effector position at home:', d.site_xpos[site_id])
"
```
You should see something close to `[0.55, 0, 0.62]` - if it errors, the meshdir
path is almost always the culprit.

---

## Part C: The operational-space controller (physics layer)

This is the layer that converts "I want the hand to accelerate this way" into
joint torques. Create `src/robot_interface.py`:

```python
"""MuJoCo wrapper: Panda arm + translational-only operational space
controller (Khatib OSC), used to make the physical robot's Cartesian
acceleration track whatever acceleration the impedance/game model (eq. 3-5
of the paper) prescribes.
"""
import numpy as np
import mujoco


class PandaOSC:
    def __init__(self, model_path, ee_site_name="attachment_site", home_key="home",
                 kp_null=10.0, kd_null=4.0, reg_eps=1e-6):
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, home_key)
        mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        mujoco.mj_forward(self.model, self.data)

        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, ee_site_name)
        self.nv = self.model.nv
        self.q_posture = self.data.qpos.copy()  # nullspace target = home posture
        self.kp_null = kp_null
        self.kd_null = kd_null
        self.reg_eps = reg_eps
        self._renderer = None

    # ---- state readout ----
    def ee_position(self):
        return self.data.site_xpos[self.site_id].copy()

    def ee_jacobian_pos(self):
        Jp = np.zeros((3, self.nv))
        Jr = np.zeros((3, self.nv))
        mujoco.mj_jacSite(self.model, self.data, Jp, Jr, self.site_id)
        return Jp

    def ee_velocity(self, Jp=None):
        if Jp is None:
            Jp = self.ee_jacobian_pos()
        return Jp @ self.data.qvel

    def mass_matrix(self):
        M = np.zeros((self.nv, self.nv))
        mujoco.mj_fullM(self.model, M, self.data.qM)
        return M

    def manipulability(self, Jp=None):
        if Jp is None:
            Jp = self.ee_jacobian_pos()
        return float(np.sqrt(max(np.linalg.det(Jp @ Jp.T), 0.0)))

    # ---- control ----
    def compute_torque(self, xddot_cmd):
        """Khatib operational-space control, translational task only, with a
        light nullspace posture regularizer for the redundant DOF.
        """
        Jp = self.ee_jacobian_pos()
        M = self.mass_matrix()
        Minv = np.linalg.inv(M)

        Lambda_inv = Jp @ Minv @ Jp.T + self.reg_eps * np.eye(3)
        Lambda = np.linalg.inv(Lambda_inv)

        F_task = Lambda @ xddot_cmd
        tau_task = Jp.T @ F_task

        Jbar_T = Minv @ Jp.T @ Lambda  # dynamically-consistent pseudo-inverse transpose
        N = np.eye(self.nv) - Jp.T @ Jbar_T.T

        tau_posture = -self.kp_null * (self.data.qpos - self.q_posture) - self.kd_null * self.data.qvel
        tau_null = N.T @ tau_posture

        tau = tau_task + self.data.qfrc_bias + tau_null
        return tau, Jp

    def step(self, tau):
        self.data.ctrl[:] = tau
        mujoco.mj_step(self.model, self.data)

    # ---- offscreen rendering (for video export) ----
    def render_frame(self, camera="side", width=640, height=480):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()
```

**Why each piece exists:**
- `Lambda = (J M⁻¹ Jᵀ)⁻¹` is the hand's effective mass as seen through the
  Jacobian - "how heavy does the hand feel in this direction."
- `tau_task = Jᵀ F_task` converts the needed hand-space force into joint
  torques (Jacobian-transpose force mapping).
- `self.data.qfrc_bias` is MuJoCo's own gravity+Coriolis compensation - add
  it as a feedforward term so the arm doesn't fight gravity.
- The nullspace term (`N.T @ tau_posture`) uses the arm's 4 redundant DOF (7
  joints controlling only 3 numbers) to gently pull toward the home posture,
  without disturbing the hand's actual motion at all.

**Verify #1 - gravity compensation (command zero, arm should not move):**
```bash
python3 -c "
import sys, numpy as np; sys.path.insert(0,'src')
from robot_interface import PandaOSC
robot = PandaOSC('models/panda_scene.xml')
p0 = robot.ee_position()
for i in range(2000):
    tau, _ = robot.compute_torque(np.zeros(3))
    robot.step(tau)
print('drift after 4s of zero command:', np.linalg.norm(robot.ee_position()-p0))
"
```
Expect drift essentially `0.0`. If the arm sags or drifts, something is wrong
with the mass matrix / bias term wiring before you go any further.

**Verify #2 - can it actually track a target:**
```bash
python3 -c "
import sys, numpy as np; sys.path.insert(0,'src')
from robot_interface import PandaOSC
robot = PandaOSC('models/panda_scene.xml')
target = robot.ee_position() + np.array([0.0, 0.2, 0.05])
for i in range(3000):
    Jp = robot.ee_jacobian_pos()
    pos = robot.ee_position(); vel = Jp @ robot.data.qvel
    xddot_cmd = 400*(target-pos) - 40*vel
    tau, _ = robot.compute_torque(xddot_cmd)
    robot.step(tau)
print('tracking error:', np.linalg.norm(robot.ee_position()-target))
"
```
Expect an error near zero (sub-millimeter). **Do not proceed until both of
these pass** - everything else is built on top of this controller working.

---

## Part D: The pure math layer - impedance dynamics (no MuJoCo needed)

This layer is just linear algebra and is fully testable without any physics
simulator. Create `src/dynamics.py`:

```python
"""Cartesian impedance state-space model (paper eq. 4-5), reduced to the
translational-only case used in the paper's Experiment A parameterization
(state z = [x, y, z, vx, vy, vz], 6-dim; human/robot inputs are 3D forces).
"""
import numpy as np


def build_state_space(Mi: np.ndarray, Ci: np.ndarray, Ki: np.ndarray):
    """Build the linear impedance system ``z_dot = A z + Bh uh + Br ur``.

    Mi, Ci, Ki: (3,3) desired inertia/damping/stiffness matrices (eq. 4).
    Returns A (6,6), Bh (6,3), Br (6,3). Bh == Br since both players apply
    a Cartesian force to the same virtual mass-spring-damper.
    """
    Mi_inv = np.linalg.inv(Mi)

    A = np.zeros((6, 6))
    A[0:3, 3:6] = np.eye(3)
    A[3:6, 0:3] = -Mi_inv @ Ki
    A[3:6, 3:6] = -Mi_inv @ Ci

    B = np.zeros((6, 3))
    B[3:6, :] = Mi_inv

    return A, B.copy(), B.copy()
```

This is just the classic "mass-spring-damper as a first-order system" trick:
state = [position, velocity], and `ż = Az + Bu` encodes
`Mi·v̇ = -Ci·v - Ki·x + u` plus the trivial `ẋ = v`.

**Verify (check eigenvalues make physical sense):**
```bash
python3 -c "
import sys, numpy as np; sys.path.insert(0,'src')
from dynamics import build_state_space
Mi = np.diag([10.,10.,10.]); Ci = np.diag([100.,100.,100.])
A_stiff, _, _ = build_state_space(Mi, Ci, np.diag([200.,200.,200.]))
A_free, _, _ = build_state_space(Mi, Ci, np.diag([0.,0.,0.]))
print('with stiffness, eigenvalues:', np.linalg.eigvals(A_stiff))   # all negative real parts -> stable
print('zero stiffness, eigenvalues:', np.linalg.eigvals(A_free))     # some exactly 0 -> no restoring force, expected
"
```

---

## Part E: The two differential games

Create `src/riccati.py`:

```python
"""Solvers for the two differential-game formulations in the paper:

- Cooperative game (Sec. II-B2): a single LQR problem, solved directly
  with the Algebraic Riccati Equation (eq. 25).
- Non-cooperative game (Sec. II-B1): a coupled pair of Riccati equations
  (eq. 13) with no closed form in general. Solved here with the standard
  Gauss-Seidel fixed-point iteration used for coupled LQ Nash games
  (the same family of algorithm referenced by the paper as [41]).
"""
import numpy as np
from scipy.linalg import solve_continuous_are


def solve_cooperative(A, B, Qc, Rc):
    """Solve the single-player LQR problem of eq. (23)/(25).

    Returns (K, P) with u = -K @ z_tilde, z_tilde = z - z_ref.
    """
    P = solve_continuous_are(A, B, Qc, Rc)
    K = np.linalg.solve(Rc, B.T @ P)
    return K, P


def solve_noncooperative(
    A, Bh, Br, Qh, Qr, Rh, Rr,
    Rhr=None, Rrh=None,
    max_iter=200, tol=1e-10,
):
    """Solve the coupled Riccati equations (eq. 13) for the Nash equilibrium
    of the non-cooperative game.

    Rhr: weight the human's cost puts on the robot's control input u_r
         (defaults to zero, i.e. players don't penalize the opponent's effort).
    Rrh: weight the robot's cost puts on the human's control input u_h.

    Returns (Kh_nc, Kr_nc, Ph, Pr).
    """
    n = A.shape[0]
    if Rhr is None:
        Rhr = np.zeros_like(Rr)
    if Rrh is None:
        Rrh = np.zeros_like(Rh)

    Rh_inv = np.linalg.inv(Rh)
    Rr_inv = np.linalg.inv(Rr)

    Sh = Bh @ Rh_inv @ Bh.T
    Sr = Br @ Rr_inv @ Br.T
    Srh = Br @ Rr_inv @ Rhr @ Rr_inv @ Br.T   # S_{r,h}, enters the human's equation
    Shr = Bh @ Rh_inv @ Rrh @ Rh_inv @ Bh.T   # S_{h,r}, enters the robot's equation

    Ph = np.zeros((n, n))
    Pr = np.zeros((n, n))

    for _ in range(max_iter):
        Ph_prev, Pr_prev = Ph, Pr

        A_h = A - Sr @ Pr_prev
        Qh_eff = Qh + Pr_prev @ Srh @ Pr_prev
        Ph = solve_continuous_are(A_h, Bh, Qh_eff, Rh)

        A_r = A - Sh @ Ph
        Qr_eff = Qr + Ph @ Shr @ Ph
        Pr = solve_continuous_are(A_r, Br, Qr_eff, Rr)

        if max(np.linalg.norm(Ph - Ph_prev), np.linalg.norm(Pr - Pr_prev)) < tol:
            break

    Kh_nc = Rh_inv @ Bh.T @ Ph
    Kr_nc = Rr_inv @ Br.T @ Pr
    return Kh_nc, Kr_nc, Ph, Pr
```

**Where the coupled-equation logic comes from:** for two players with costs
depending on both control inputs, each player's Riccati equation contains a
term with the *other* player's solution folded into an effective A-matrix and
an effective Q-matrix. There's no closed form, so we iterate: fix player 2's
solution, solve player 1 treating that as constant, then fix player 1's new
solution and solve player 2, repeat until both stop changing.

**Verify (paper's actual Experiment A numbers, check stability of both games):**
```bash
python3 -c "
import sys, numpy as np; sys.path.insert(0,'src')
from dynamics import build_state_space
from riccati import solve_cooperative, solve_noncooperative

Mi = np.diag([10.,10.,10.]); Ci = np.diag([100.,100.,100.]); Ki = np.diag([0.,0.,0.])
A, Bh, Br = build_state_space(Mi, Ci, Ki)

Qhh = np.diag([1,1,1,0.0001,0.0001,0.0001])
Rh = np.diag([0.0005,0.0005,0.0005]); Rr = np.diag([0.0001,0.0001,0.0001])
Qrr = Qhh.copy()

alpha = 0.7
Qc = alpha*Qhh + (1-alpha)*Qrr
Rc = np.block([[alpha*Rh, np.zeros((3,3))],[np.zeros((3,3)), (1-alpha)*Rr]])
Bc = np.hstack([Bh, Br])
Kgt, _ = solve_cooperative(A, Bc, Qc, Rc)
print('cooperative closed-loop eig:', np.linalg.eigvals(A - Bc@Kgt))   # expect all negative

Kh_nc, Kr_nc, _, _ = solve_noncooperative(A, Bh, Br, alpha*Qhh, (1-alpha)*Qrr, Rh, Rr)
print('non-cooperative closed-loop eig:', np.linalg.eigvals(A - Bh@Kh_nc - Br@Kr_nc))  # expect all negative
"
```
Both closed-loop eigenvalue sets should have strictly negative real parts.
If either game gives you a positive eigenvalue, do not proceed - the closed
loop would genuinely be unstable in simulation.

---

## Part F: Fuzzy role arbitration

The paper only shows the fuzzy membership functions as a figure, not
extractable numbers, so this is a from-scratch but structurally faithful
implementation. Create `src/fuzzy_arbitration.py`:

```python
"""Fuzzy Logic role-arbitration module (paper Sec. II-D, eq. 27-32)."""
import numpy as np


def _trap_down(x, a, b):
    """1 for x <= a, 0 for x >= b, linear ramp down in between (danger when x small)."""
    if x <= a:
        return 1.0
    if x >= b:
        return 0.0
    return (b - x) / (b - a)


def _trap_up(x, a, b):
    """0 for x <= a, 1 for x >= b, linear ramp up in between (safe when x large)."""
    return 1.0 - _trap_down(x, a, b)


class FuzzyArbitration:
    """Computes the Role-Arbitration weight alpha in [0, 1] from four indices.

    alpha ~ 0   -> non-cooperative game, robot takes the lead (danger)
    alpha ~ 1   -> cooperative game, human leads (safe, far from target)
    alpha ~ 0.5 -> cooperative game, shared/balanced effort
    """

    def __init__(
        self,
        mu_thresh=(0.03, 0.08),
        obstacle_thresh=(0.08, 0.20),
        workspace_thresh=(0.05, 0.15),
        target_thresh=(0.03, 0.08, 0.20, 0.35),
    ):
        self.mu_thresh = mu_thresh
        self.obstacle_thresh = obstacle_thresh
        self.workspace_thresh = workspace_thresh
        self.target_thresh = target_thresh

    def memberships(self, mu, do, dws, dtrg):
        mu_low = _trap_down(mu, *self.mu_thresh)
        mu_fine = 1.0 - mu_low
        do_low = _trap_down(do, *self.obstacle_thresh)
        do_ok = 1.0 - do_low
        dws_close = _trap_down(dws, *self.workspace_thresh)
        dws_far = 1.0 - dws_close
        t1, t2, t3, t4 = self.target_thresh
        dtrg_close = _trap_down(dtrg, t1, t2)
        dtrg_far = _trap_up(dtrg, t3, t4)
        dtrg_medium = max(0.0, 1.0 - dtrg_close - dtrg_far)
        return dict(
            mu_low=mu_low, mu_fine=mu_fine, do_low=do_low, do_ok=do_ok,
            dws_close=dws_close, dws_far=dws_far,
            dtrg_close=dtrg_close, dtrg_medium=dtrg_medium, dtrg_far=dtrg_far,
        )

    def compute_alpha(self, mu, do, dws, dtrg):
        m = self.memberships(mu, do, dws, dtrg)
        # Any single danger indicator pulls alpha low (robot takes the lead).
        rule_low = max(m["mu_low"], m["do_low"], m["dws_close"], m["dtrg_close"])
        # All indices safe and still far from the target -> alpha high.
        rule_high = min(m["mu_fine"], m["do_ok"], m["dws_far"], m["dtrg_far"])
        # All indices safe but approaching the target -> alpha shared.
        rule_shared = min(m["mu_fine"], m["do_ok"], m["dws_far"], m["dtrg_medium"])

        weights = np.array([rule_low, rule_shared, rule_high])
        centers = np.array([0.1, 0.5, 0.9])
        total = weights.sum()
        if total < 1e-9:
            return 0.5
        return float(np.clip((weights * centers).sum() / total, 0.0, 1.0))
```

**Design decision worth understanding:** the paper's rule text (extracted from
a figure) literally shows "or" joining every condition, including the "safe"
rules - taken completely literally that would make the "high" bucket fire
almost unconditionally (any single safe indicator would be enough), which
contradicts the paper's own plots. The behaviorally-consistent, safety-first
reading used here is: ANY danger indicator pulls alpha low (OR/max), but alpha
only rises when ALL indices are simultaneously safe (AND/min). This is a
judgment call, documented so you know it's not a literal transcription.

**Verify (sweep danger scenarios, confirm sensible output):**
```bash
python3 -c "
import sys; sys.path.insert(0,'src')
from fuzzy_arbitration import FuzzyArbitration
fz = FuzzyArbitration()
print('all safe, far from target:', fz.compute_alpha(0.15, 0.30, 0.30, 0.40))   # expect high, ~0.9
print('near obstacle:           ', fz.compute_alpha(0.15, 0.02, 0.30, 0.40))   # expect low, ~0.1
print('near singularity:        ', fz.compute_alpha(0.01, 0.30, 0.30, 0.40))   # expect low, ~0.1
print('near target:             ', fz.compute_alpha(0.15, 0.30, 0.30, 0.02))   # expect low, ~0.1
"
```

---

## Part G: The human model

Since there's no real human, script one to behave exactly like the theoretical
player the paper's own equations assume - a state-feedback controller chasing
a *hidden* target the robot cannot see directly. Create `src/human_model.py`:

```python
"""Scripted human (ground truth) and the robot-side human-reference
estimator (paper eq. 26, Sec. II-C).
"""
import numpy as np
from scipy.linalg import solve_continuous_are


def solve_standalone_human_gain(A, Bh, Qhh, Rh):
    """Kh_true: gain of a human acting alone (no robot opponent) - the
    single-player LQR solution of the human's own cost, ignoring the robot.
    """
    P = solve_continuous_are(A, Bh, Qhh, Rh)
    return np.linalg.solve(Rh, Bh.T @ P)


class ScriptedHuman:
    """Ground-truth human: a state-feedback player chasing a hidden path."""

    def __init__(self, Kh_true, hidden_path, force_limit=40.0):
        self.Kh_true = Kh_true
        self.hidden_path = hidden_path
        self.force_limit = force_limit

    def hidden_reference(self, t):
        pos, vel = self.hidden_path.state(t)
        return np.concatenate([pos, vel])

    def force(self, z_current, t):
        zref_h_true = self.hidden_reference(t)
        uh = -self.Kh_true @ (z_current - zref_h_true)
        norm = np.linalg.norm(uh)
        if norm > self.force_limit:
            uh = uh * (self.force_limit / norm)
        return uh


class HumanReferenceEstimator:
    """Robot-side online estimate of the human's desired position (eq. 26).

    xref_h(+) = xref_h(-) + Kp_h * uh
    The velocity component of zref_h is always zero (paper: humans care
    about position/visual feedback, not velocity).
    """

    def __init__(self, initial_position, Kp_h=1e-4):
        self.xref_h = np.array(initial_position, dtype=float)
        self.Kp_h = Kp_h

    def update(self, uh_measured):
        self.xref_h = self.xref_h + self.Kp_h * uh_measured
        return self.xref_h

    def reference_state(self):
        return np.concatenate([self.xref_h, np.zeros(3)])
```

**Important calibration lesson (a real bug we hit):** the estimator's `Kp_h`
gain is an integrator that accumulates every control step. The first
value we tried (`0.01`) caused the estimated human target to fly off to
tens of meters away within a few seconds - because it's called at 100 Hz for
several seconds, even a "small-looking" per-step gain compounds enormously.
**Before trusting a gain like this inside a full simulation, test it standalone
against a synthetic force profile:**
```bash
python3 -c "
import sys, numpy as np; sys.path.insert(0,'src')
from human_model import HumanReferenceEstimator
dt = 0.01
for Kp_h in [0.01, 0.001, 0.0002, 0.00005]:
    est = HumanReferenceEstimator(np.array([0.5,-0.3,0.5]), Kp_h=Kp_h)
    for i in range(300):  # 3 seconds at 100 Hz
        t = i*dt
        f = np.array([0, 25*np.sin(np.pi*t/3.0), 0])  # a plausible force profile
        est.update(f)
    print(f'Kp_h={Kp_h}: estimated position after 3s =', est.xref_h)
"
```
You want the estimate to move a *sensible* fraction of the real ~0.6m task
displacement, not blow up. This project settled on `Kp_h=1e-4` after this
exact test.

---

## Part H: Trajectories

Create `src/trajectory.py`:

```python
"""Minimum-jerk waypoint trajectories, used both for the robot's own nominal
(obstacle-aware) plan and for the scripted human's naive (obstacle-unaware)
intended path.
"""
import numpy as np


def _min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    frac = 10 * s**3 - 15 * s**4 + 6 * s**5
    dfrac_ds = 30 * s**2 - 60 * s**3 + 30 * s**4
    return frac, dfrac_ds


class WaypointPath:
    """Piecewise minimum-jerk path through 3D Cartesian waypoints."""

    def __init__(self, waypoints):
        self.times = np.array([t for t, _ in waypoints])
        self.positions = np.array([p for _, p in waypoints])
        assert np.all(np.diff(self.times) > 0), "waypoint times must increase"

    @property
    def duration(self):
        return self.times[-1]

    def state(self, t):
        t = float(np.clip(t, self.times[0], self.times[-1]))
        idx = int(np.searchsorted(self.times, t, side="right") - 1)
        idx = min(idx, len(self.times) - 2)
        t0, t1 = self.times[idx], self.times[idx + 1]
        p0, p1 = self.positions[idx], self.positions[idx + 1]
        seg_dur = t1 - t0
        s = (t - t0) / seg_dur if seg_dur > 0 else 1.0
        frac, dfrac_ds = _min_jerk(s)
        pos = p0 + (p1 - p0) * frac
        vel = (p1 - p0) * dfrac_ds / seg_dur if seg_dur > 0 else np.zeros(3)
        return pos, vel

    def position(self, t):
        return self.state(t)[0]


def build_nominal_path(
    start, target, obstacle_center, obstacle_radius,
    avoid_axis=(0.0, 0.0, 1.0), clearance=0.05,
    t_reach=3.0, t_pause=0.5, t_return=3.0,
):
    """Build the robot's own collision-free plan: straight line from start to
    target and back, bumped along `avoid_axis` around the midpoint by enough
    to clear the known obstacle, with a short pause at the target.
    """
    start = np.asarray(start, dtype=float)
    target = np.asarray(target, dtype=float)
    obstacle_center = np.asarray(obstacle_center, dtype=float)
    axis = np.asarray(avoid_axis, dtype=float)
    axis = axis / np.linalg.norm(axis)

    midpoint = 0.5 * (start + target)
    to_obstacle = obstacle_center - midpoint
    needed = obstacle_radius + clearance
    sign = -1.0 if np.dot(to_obstacle, axis) > 0 else 1.0
    detour_point = midpoint + axis * needed * sign

    t0, t1, t2 = 0.0, t_reach * 0.5, t_reach
    t3 = t_reach + t_pause
    t4, t5 = t3 + t_return * 0.5, t3 + t_return

    waypoints = [
        (t0, start), (t1, detour_point), (t2, target),
        (t3, target), (t4, detour_point), (t5, start),
    ]
    return WaypointPath(waypoints)
```

**Verify (nominal path actually clears the obstacle):**
```bash
python3 -c "
import sys, numpy as np; sys.path.insert(0,'src')
from trajectory import build_nominal_path
start=np.array([0.5,-0.3,0.5]); target=np.array([0.5,0.3,0.5]); obs=np.array([0.5,0.0,0.5])
path = build_nominal_path(start, target, obs, obstacle_radius=0.06, clearance=0.05)
min_dist = min(np.linalg.norm(path.state(t)[0]-obs) for t in np.linspace(0, path.duration, 200))
print('min distance to obstacle center:', min_dist, '(must stay above radius 0.06)')
"
```

---

## Part I: Wire the three controllers together

This is where the physics layer (Part C) and the math layer (Parts D-H)
finally connect. Create `src/controller.py`:

```python
"""The three controllers compared in the paper's Experiment A (Remark 3):
Role Arbitration (RA/GT), standard Impedance (IMP), and Manual Guidance (MG).
"""
import numpy as np
from dynamics import build_state_space
from riccati import solve_cooperative, solve_noncooperative
from fuzzy_arbitration import FuzzyArbitration
from human_model import HumanReferenceEstimator

# ---- shared impedance parameters (paper's Experiment A, Sec. III-B) ----
MI = np.diag([10.0, 10.0, 10.0])
CI = np.diag([100.0, 100.0, 100.0])
KI_RA_MG = np.diag([0.0, 0.0, 0.0])
KI_IMP = np.diag([200.0, 200.0, 200.0])

QHH = np.diag([1.0, 1.0, 1.0, 0.0001, 0.0001, 0.0001])
RH = np.diag([0.0005, 0.0005, 0.0005])
RR = np.diag([0.0001, 0.0001, 0.0001])
QRR = QHH.copy()  # symmetric-cost assumption, not published in the paper

ALPHA_TH = 0.5


def impedance_acceleration(Mi, Ci, Ki, pos, vel, x0, v0, uh, ur):
    return np.linalg.solve(Mi, -Ci @ (vel - v0) - Ki @ (pos - x0) + uh + ur)


class RoleArbitrationController:
    def __init__(self, initial_human_estimate, Kp_h=1e-4):
        self.A, self.Bh, self.Br = build_state_space(MI, CI, KI_RA_MG)
        self.fuzzy = FuzzyArbitration()
        self.human_est = HumanReferenceEstimator(initial_human_estimate, Kp_h=Kp_h)
        self.last_alpha = 1.0

    def compute_ur(self, z, zref_r, uh_measured, mu, do, dws, dtrg):
        self.human_est.update(uh_measured)
        zref_h = self.human_est.reference_state()
        alpha = self.fuzzy.compute_alpha(mu, do, dws, dtrg)
        self.last_alpha = alpha

        if alpha >= ALPHA_TH:
            Qh = alpha * QHH
            Qr = (1 - alpha) * QRR
            Qc = Qh + Qr
            Rc = np.block([[alpha*RH, np.zeros((3,3))], [np.zeros((3,3)), (1-alpha)*RR]])
            Bc = np.hstack([self.Bh, self.Br])
            Kgt, _ = solve_cooperative(self.A, Bc, Qc, Rc)
            zref = alpha * zref_h + (1 - alpha) * zref_r
            Kr = Kgt[3:6, :]
            ur = -Kr @ (z - zref)
        else:
            Qh_nc = alpha * QHH
            Qr_nc = (1 - alpha) * QRR
            _, Kr_nc, _, _ = solve_noncooperative(self.A, self.Bh, self.Br, Qh_nc, Qr_nc, RH, RR)
            ur = -Kr_nc @ (z - zref_r)

        return ur, alpha
```

**How the three controllers map to one equation** (this is the paper's own
"Remark 3" - all three use the same `impedance_acceleration` formula above,
just with different `Ki` and `ur`):

| Controller | `Ki` | `ur` |
|---|---|---|
| IMP | `diag(200,200,200)` | `0` |
| MG  | `diag(0,0,0)` | `0` |
| RA  | `diag(0,0,0)` | game-theoretic feedback law above |

---

## Part J: Metrics

Create `src/metrics.py` (implements the paper's eq. 33-36):

```python
"""Evaluation indices from the paper, Sec. III-A (eq. 33-36)."""
import numpy as np


class TrialLog:
    def __init__(self):
        self.t, self.pos, self.force, self.alpha = [], [], [], []

    def add(self, t, pos, force, alpha=None):
        self.t.append(t)
        self.pos.append(np.array(pos))
        self.force.append(np.array(force))
        self.alpha.append(alpha)

    def as_arrays(self):
        return (np.array(self.t), np.array(self.pos), np.array(self.force),
                np.array([a if a is not None else np.nan for a in self.alpha]))


def interaction_force_index(force, threshold=1.0):
    mags = np.linalg.norm(force, axis=1)
    above = mags[mags > threshold]
    return float(np.mean(above)) if len(above) else 0.0


def collision_percentage(pos, obstacle_center, obstacle_radius, contact_margin=0.001):
    dist_to_surface = np.linalg.norm(pos - obstacle_center, axis=1) - obstacle_radius
    return float(100.0 * np.mean(dist_to_surface < contact_margin))


def workspace_violation_percentage(pos, base_position, workspace_radius):
    dist_from_base = np.linalg.norm(pos - base_position, axis=1)
    return float(100.0 * np.mean(dist_from_base > workspace_radius))


def target_reach_error(final_pos, target_pos):
    return float(np.linalg.norm(np.asarray(final_pos) - np.asarray(target_pos)))
```

---

## Part K: The main experiment script

Create `run_experiment_A.py` in the project root (full contents - this ties
every previous part together into one runnable experiment):

```python
"""Reproduction of Experiment A from Franceschi, Pedrocchi & Beschi,
"Human-Robot Role Arbitration via Differential Game Theory" (IEEE TASE 2024).
"""
import os, shutil, subprocess, sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

sys.path.insert(0, "src")
from robot_interface import PandaOSC
from trajectory import WaypointPath, build_nominal_path
from human_model import solve_standalone_human_gain, ScriptedHuman
from controller import (RoleArbitrationController, MI, CI, KI_RA_MG, KI_IMP,
                         QHH, RH, impedance_acceleration)
from dynamics import build_state_space
import metrics

MODEL_PATH = "models/panda_scene.xml"
START = np.array([0.5, -0.3, 0.5])
TARGET = np.array([0.5, 0.3, 0.5])
OBSTACLE_CENTER = np.array([0.5, 0.0, 0.5])
OBSTACLE_RADIUS = 0.06
WORKSPACE_RADIUS = 0.95   # see Part L for why this specific number
BASE_POSITION = np.array([0.0, 0.0, 0.0])

T_REACH, T_PAUSE, T_RETURN = 3.0, 0.5, 3.0
CONTROL_DECIMATION = 5     # control/game update at 100 Hz (physics runs at 500 Hz)
VIDEO_FPS = 30
FRAMES_DIR, VIDEOS_DIR = "results/_frames", "results/videos"


def active_goal(t):
    return TARGET if t < (T_REACH + T_PAUSE) else START


def run_trial(mode, human, record=False):
    robot = PandaOSC(MODEL_PATH)
    nominal_path = build_nominal_path(START, TARGET, OBSTACLE_CENTER, OBSTACLE_RADIUS,
                                       t_reach=T_REACH, t_pause=T_PAUSE, t_return=T_RETURN)
    duration = nominal_path.duration
    ra_controller = RoleArbitrationController(initial_human_estimate=START.copy()) if mode == "RA" else None
    log = metrics.TrialLog()
    Ki = KI_IMP if mode == "IMP" else KI_RA_MG
    ur, alpha = np.zeros(3), None

    frame_dir, frame_skip, frame_count = None, 0, 0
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

    video_path = encode_video(frame_dir, mode) if record else None
    return log, nominal_path, video_path


def encode_video(frame_dir, mode):
    os.makedirs(VIDEOS_DIR, exist_ok=True)
    output_path = os.path.join(VIDEOS_DIR, f"{mode}.mp4")
    cmd = ["ffmpeg", "-y", "-framerate", str(VIDEO_FPS),
           "-i", os.path.join(frame_dir, "frame_%05d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", output_path]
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
    hidden_path = WaypointPath([(0.0, START), (T_REACH, TARGET), (T_REACH+T_PAUSE, TARGET),
                                 (T_REACH+T_PAUSE+T_RETURN, START)])
    human = ScriptedHuman(Kh_true, hidden_path)
    record = "--novideo" not in sys.argv

    results, logs, video_paths, nominal = {}, {}, {}, None
    print("Running Experiment A (obstacle unknown to the human)...")
    for mode in ["RA", "IMP", "MG"]:
        log, nominal_path, video_path = run_trial(mode, human, record=record)
        logs[mode] = log; nominal = nominal_path; video_paths[mode] = video_path
        results[mode] = summarize(mode, log)

    make_plots(logs, nominal, results)
    if record:
        combined = make_side_by_side_video(video_paths)
        shutil.rmtree(FRAMES_DIR, ignore_errors=True)
        print(f"Saved per-controller videos in {VIDEOS_DIR}/ and combined comparison video: {combined}")


def make_side_by_side_video(video_paths):
    output_path = os.path.join(VIDEOS_DIR, "comparison_side_by_side.mp4")
    modes = ["RA", "IMP", "MG"]
    inputs = []
    for m in modes:
        inputs += ["-i", video_paths[m]]
    filter_complex = "".join(f"[{i}:v]" for i in range(len(modes))) + f"hstack=inputs={len(modes)}[out]"
    cmd = ["ffmpeg", "-y", *inputs, "-filter_complex", filter_complex, "-map", "[out]",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", output_path]
    subprocess.run(cmd, check=True, capture_output=True)
    return output_path


def make_plots(logs, nominal_path, results):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    ax = axes[0, 0]
    ts = np.linspace(0, nominal_path.duration, 400)
    nom_pos = np.array([nominal_path.position(tt) for tt in ts])
    ax.plot(nom_pos[:, 1], nom_pos[:, 2], "k--", label="nominal (robot-known) path")
    colors = {"RA": "tab:blue", "IMP": "tab:green", "MG": "tab:red"}
    for mode, log in logs.items():
        _, pos, _, _ = log.as_arrays()
        ax.plot(pos[:, 1], pos[:, 2], color=colors[mode], label=mode)
    theta = np.linspace(0, 2*np.pi, 100)
    ax.plot(OBSTACLE_CENTER[1]+OBSTACLE_RADIUS*np.cos(theta), OBSTACLE_CENTER[2]+OBSTACLE_RADIUS*np.sin(theta),
            "orange", label="obstacle")
    ax.set_xlabel("y [m]"); ax.set_ylabel("z [m]")
    ax.set_title("End-effector trajectory (Fig. 9 style)"); ax.legend(fontsize=8); ax.axis("equal")

    ax = axes[0, 1]
    t, _, _, alpha = logs["RA"].as_arrays()
    ax.plot(t, alpha, color="tab:blue")
    ax.axhline(0.5, color="gray", linestyle=":", label="alpha_th")
    ax.set_xlabel("time [s]"); ax.set_ylabel("alpha")
    ax.set_title("RA arbitration weight (Fig. 10a style)"); ax.legend(fontsize=8)

    ax = axes[1, 0]
    modes = list(logs.keys())
    ax.bar(modes, [results[m]["F"] for m in modes], color=[colors[m] for m in modes])
    ax.set_ylabel("interaction force index F [N]"); ax.set_title("Human effort (Fig. 15 style)")

    ax = axes[1, 1]
    x = np.arange(len(modes)); width = 0.35
    ax.bar(x - width/2, [results[m]["C"] for m in modes], width, label="collision %")
    ax2 = ax.twinx()
    ax2.bar(x + width/2, [results[m]["reach_err"]*1000 for m in modes], width, color="gray",
            label="target reach err [mm]")
    ax.set_xticks(x); ax.set_xticklabels(modes)
    ax.set_ylabel("collision %"); ax2.set_ylabel("target reach error [mm]")
    ax.set_title("Collision avoidance & precision (Fig. 10b/16 style)")
    l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1+l2, lb1+lb2, fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig("results/experiment_A_comparison.png", dpi=150)
    print("Saved results/experiment_A_comparison.png")


if __name__ == "__main__":
    main()
```

**Run it:**
```bash
python3 run_experiment_A.py
```

---

## Part L: The calibration bugs you will likely also hit (and how they were diagnosed)

Running the full pipeline for the first time exposed two problems that no
isolated unit test caught - this is completely normal, not a sign of doing
something wrong.

**Bug 1 - meaningless workspace-violation numbers.** The first run showed
85-89% workspace violation for *every* controller, regardless of behavior -
a red flag that the metric wasn't discriminating anything. Diagnosis: printed
the actual distance-from-base range along the nominal path
(`np.linalg.norm(path.state(t)[0])` swept over `t`) and found it sits between
0.76m and 0.79m - *above* the `WORKSPACE_RADIUS=0.75` we'd guessed, so
violation was structurally guaranteed regardless of controller quality. Fix:
measure first, then set the threshold comfortably beyond the nominal path's
natural range (`0.95`), so the metric only fires on genuine overshoot.

**Bug 2 - RA's target-reach error exploded to 622mm.** Traced to the
`HumanReferenceEstimator`'s gain (`Kp_h`) being far too large for a value
that accumulates every control step over hundreds of steps - see Part G's
calibration test for exactly how this was diagnosed and fixed.

**General lesson:** whenever a metric looks suspiciously uniform across all
conditions, or a number is absurdly large, don't tune blindly - write a tiny
standalone script that isolates just the suspicious quantity (a distance
range, a gain's cumulative effect) and inspect it directly before touching
the parameter.

---

## Part M: Visualization - live viewer

Beyond the plot and MP4s that `run_experiment_A.py` already produces, you can
watch a controller live in MuJoCo's own interactive window. Create
`watch_experiment_A.py` in the project root:

```python
"""Watch one controller of Experiment A live in MuJoCo's interactive viewer.

Usage (macOS requires the special mjpython launcher for the GUI):
    mjpython watch_experiment_A.py RA
    mjpython watch_experiment_A.py MG 0.5   # half speed
"""
import sys, time
import numpy as np
import mujoco
import mujoco.viewer

sys.path.insert(0, "src")
from run_experiment_A import (MODEL_PATH, START, TARGET, OBSTACLE_CENTER, OBSTACLE_RADIUS,
                               WORKSPACE_RADIUS, BASE_POSITION, T_REACH, T_PAUSE, T_RETURN,
                               CONTROL_DECIMATION, active_goal)
from robot_interface import PandaOSC
from trajectory import WaypointPath, build_nominal_path
from human_model import solve_standalone_human_gain, ScriptedHuman
from controller import (RoleArbitrationController, MI, CI, KI_RA_MG, KI_IMP,
                         QHH, RH, impedance_acceleration)
from dynamics import build_state_space


def main():
    mode = sys.argv[1].upper() if len(sys.argv) > 1 else "RA"
    speed = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0

    robot = PandaOSC(MODEL_PATH)
    nominal_path = build_nominal_path(START, TARGET, OBSTACLE_CENTER, OBSTACLE_RADIUS,
                                       t_reach=T_REACH, t_pause=T_PAUSE, t_return=T_RETURN)
    duration = nominal_path.duration
    dt = robot.model.opt.timestep

    A, Bh, _ = build_state_space(MI, CI, KI_RA_MG)
    Kh_true = solve_standalone_human_gain(A, Bh, QHH, RH)
    hidden_path = WaypointPath([(0.0, START), (T_REACH, TARGET), (T_REACH+T_PAUSE, TARGET),
                                 (T_REACH+T_PAUSE+T_RETURN, START)])
    human = ScriptedHuman(Kh_true, hidden_path)

    ra_controller = RoleArbitrationController(initial_human_estimate=START.copy()) if mode == "RA" else None
    Ki = KI_IMP if mode == "IMP" else KI_RA_MG
    ur, xddot_cmd = np.zeros(3), np.zeros(3)

    n_steps = int(round(duration / dt))
    with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
        start_wall = time.time()
        for step in range(n_steps):
            if not viewer.is_running():
                break
            t = step * dt
            if step % CONTROL_DECIMATION == 0:
                Jp = robot.ee_jacobian_pos()
                pos = robot.ee_position(); vel = Jp @ robot.data.qvel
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


if __name__ == "__main__":
    main()
```

Run it (macOS needs the `mjpython` launcher that ships with the `mujoco` pip
package, because macOS requires GUI code on the main thread):
```bash
mjpython watch_experiment_A.py RA
```

---

## Part N: Sharing it

```bash
git add -A
git commit -m "Initial reproduction"
gh auth login          # one-time interactive browser login
gh repo create your-repo-name --public --source=. --remote=origin --push
```
Anyone can then get the whole thing with `git clone <the URL gh prints>`.

---

## Summary of the build order (for quick reference)

1. Get robot model (Part A) → verify it loads.
2. Build torque-controlled scene (Part B) → verify end-effector position.
3. Build OSC controller (Part C) → verify gravity comp (zero drift) and
   target tracking, **before writing any more code**.
4. Build impedance state-space (Part D) → verify eigenvalues.
5. Build both differential games (Part E) → verify closed-loop stability.
6. Build fuzzy arbitration (Part F) → verify against synthetic danger/safe inputs.
7. Build human model + estimator (Part G) → verify the estimator gain against
   a synthetic force profile *before* using it live.
8. Build trajectories (Part H) → verify the nominal path clears the obstacle.
9. Only now connect everything into the three controllers (Part I).
10. Add metrics (Part J).
11. Write the experiment runner (Part K), run it, expect to find and fix 1-2
    calibration issues (Part L) - this is normal.
12. Add visualization (Part M).
13. Share it (Part N).

The single most transferable habit here: **never connect two untested things
together.** Every part above has its own verification step for a reason.
