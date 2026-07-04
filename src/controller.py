"""The three controllers compared in the paper's Experiment A (Remark 3):
Role Arbitration (RA/GT), standard Impedance (IMP), and Manual Guidance (MG).

All three share the same underlying virtual impedance ODE (eq. 4):
    Mi (xddot - xddot0) + Ci (xdot - xdot0) + Ki (x - x0) = uh + ur
and differ only in Ki and how ur is produced (Remark 3 of the paper):
    IMP: ur = 0,                Ki = diag(200,200,200), x0 = robot's own nominal path
    MG:  ur = 0,                Ki = 0
    RA:  ur = game-theoretic feedback law, Ki = 0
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
# Symmetric-cost assumption (not given numerically in the paper): the robot
# weighs its own reference tracking the same way the human does, and neither
# player's state cost directly penalizes the opponent's target (Qh,r = Qr,h = 0).
QRR = QHH.copy()

ALPHA_TH = 0.5


def impedance_acceleration(Mi, Ci, Ki, pos, vel, x0, v0, uh, ur):
    return np.linalg.solve(Mi, -Ci @ (vel - v0) - Ki @ (pos - x0) + uh + ur)


class RoleArbitrationController:
    """Implements the RA/GT controller: fuzzy alpha -> cooperative or
    non-cooperative game -> ur.
    """

    def __init__(self, initial_human_estimate, Kp_h=1e-4):
        self.A, self.Bh, self.Br = build_state_space(MI, CI, KI_RA_MG)
        self.fuzzy = FuzzyArbitration()
        self.human_est = HumanReferenceEstimator(initial_human_estimate, Kp_h=Kp_h)
        self.last_alpha = 1.0

    def compute_ur(self, z, zref_r, uh_measured, mu, do, dws, dtrg):
        # update the online estimate of the human's desired position (eq. 26)
        self.human_est.update(uh_measured)
        zref_h = self.human_est.reference_state()
        alpha = self.fuzzy.compute_alpha(mu, do, dws, dtrg)
        self.last_alpha = alpha

        if alpha >= ALPHA_TH:
            Qh = alpha * QHH
            Qr = (1 - alpha) * QRR
            Qc = Qh + Qr  # = QHH under the symmetric-cost assumption above
            Rc = np.block([
                [alpha * RH, np.zeros((3, 3))],
                [np.zeros((3, 3)), (1 - alpha) * RR],
            ])
            Bc = np.hstack([self.Bh, self.Br])
            Kgt, _ = solve_cooperative(self.A, Bc, Qc, Rc)
            zref = alpha * zref_h + (1 - alpha) * zref_r  # eq. 21 simplified
            Kr = Kgt[3:6, :]
            ur = -Kr @ (z - zref)
        else:
            Qh_nc = alpha * QHH
            Qr_nc = (1 - alpha) * QRR
            _, Kr_nc, _, _ = solve_noncooperative(
                self.A, self.Bh, self.Br, Qh_nc, Qr_nc, RH, RR
            )
            ur = -Kr_nc @ (z - zref_r)

        return ur, alpha
