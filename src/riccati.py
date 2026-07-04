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
    # S_{r,h} = Br Rr^-1 Rhr Rr^-1 Br^T  (enters the human's equation)
    Srh = Br @ Rr_inv @ Rhr @ Rr_inv @ Br.T
    # S_{h,r} = Bh Rh^-1 Rrh Rh^-1 Bh^T  (enters the robot's equation)
    Shr = Bh @ Rh_inv @ Rrh @ Rh_inv @ Bh.T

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
