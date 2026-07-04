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
