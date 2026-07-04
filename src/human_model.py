"""Scripted human (ground truth) and the robot-side human-reference
estimator (paper eq. 26, Sec. II-C).

The paper leaves human-intent identification out of scope and just assumes
some estimator is available. Since there is no real hand here, the "human"
is scripted to behave exactly like the theoretical player the games assume:
a state-feedback controller minimizing its own LQR cost with a hidden
reference trajectory the robot cannot see directly (eq. 11: uh = -Kh (z -
zref_h)). For Experiment A this hidden reference is the naive straight-line
path that ignores the obstacle ("the human does not know its presence").
"""
import numpy as np
from scipy.linalg import solve_continuous_are


def solve_standalone_human_gain(A, Bh, Qhh, Rh):
    """Kh_true: gain of a human acting alone (no robot opponent), i.e. the
    single-player LQR solution of the human's own cost (eq. 14) ignoring the
    robot's presence. Used only to script the ground-truth human's behavior.
    """
    P = solve_continuous_are(A, Bh, Qhh, Rh)
    Kh_true = np.linalg.solve(Rh, Bh.T @ P)
    return Kh_true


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
