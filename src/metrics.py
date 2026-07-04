"""Evaluation indices from the paper, Sec. III-A (eq. 33-36)."""
import numpy as np


class TrialLog:
    """Collects a time series during one simulation run."""

    def __init__(self):
        self.t = []
        self.pos = []
        self.force = []  # measured human interaction force uh
        self.alpha = []

    def add(self, t, pos, force, alpha=None):
        self.t.append(t)
        self.pos.append(np.array(pos))
        self.force.append(np.array(force))
        self.alpha.append(alpha)

    def as_arrays(self):
        return (
            np.array(self.t),
            np.array(self.pos),
            np.array(self.force),
            np.array([a if a is not None else np.nan for a in self.alpha]),
        )


def interaction_force_index(force, threshold=1.0):
    """Eq. (33): average magnitude of the interaction force over the time
    it exceeds `threshold` Newtons."""
    mags = np.linalg.norm(force, axis=1)
    above = mags[mags > threshold]
    if len(above) == 0:
        return 0.0
    return float(np.mean(above))


def collision_percentage(pos, obstacle_center, obstacle_radius, contact_margin=0.001):
    """Eq. (34): % of trajectory points within `contact_margin` of the
    obstacle surface."""
    dist_to_surface = np.linalg.norm(pos - obstacle_center, axis=1) - obstacle_radius
    return float(100.0 * np.mean(dist_to_surface < contact_margin))


def workspace_violation_percentage(pos, base_position, workspace_radius):
    """Eq. (35): % of trajectory points beyond the safe workspace radius."""
    dist_from_base = np.linalg.norm(pos - base_position, axis=1)
    return float(100.0 * np.mean(dist_from_base > workspace_radius))


def target_reach_error(final_pos, target_pos):
    """Eq. (36): Euclidean distance from end-effector to the target pose."""
    return float(np.linalg.norm(np.asarray(final_pos) - np.asarray(target_pos)))
