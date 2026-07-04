"""Minimum-jerk waypoint trajectories, used both for the robot's own nominal
(obstacle-aware) plan and for the scripted human's naive (obstacle-unaware)
intended path.
"""
import numpy as np


def _min_jerk(s):
    """Minimum-jerk time-scaling and its derivative, s in [0, 1]."""
    s = np.clip(s, 0.0, 1.0)
    frac = 10 * s**3 - 15 * s**4 + 6 * s**5
    dfrac_ds = 30 * s**2 - 60 * s**3 + 30 * s**4
    return frac, dfrac_ds


class WaypointPath:
    """Piecewise minimum-jerk path through 3D Cartesian waypoints.

    waypoints: list of (time, xyz) tuples, strictly increasing time,
    xyz as (3,) arrays. Between waypoints the path follows a minimum-jerk
    time-scaling of the straight line connecting them (a "hold" segment is
    just a waypoint pair with identical position, e.g. for the task's pause
    at the target).
    """

    def __init__(self, waypoints):
        self.times = np.array([t for t, _ in waypoints])
        self.positions = np.array([p for _, p in waypoints])
        assert np.all(np.diff(self.times) > 0), "waypoint times must increase"

    @property
    def duration(self):
        return self.times[-1]

    def state(self, t):
        """Returns (pos(3), vel(3)) at time t (clamped to [t0, tN])."""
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
    """Build the robot's own collision-free plan (stand-in for the paper's
    MoveIt!-precomputed trajectory): straight line from start to target and
    back, but bumped along `avoid_axis` around the midpoint by enough to
    clear the known obstacle, with a short pause at the target.
    """
    start = np.asarray(start, dtype=float)
    target = np.asarray(target, dtype=float)
    obstacle_center = np.asarray(obstacle_center, dtype=float)
    axis = np.asarray(avoid_axis, dtype=float)
    axis = axis / np.linalg.norm(axis)

    midpoint = 0.5 * (start + target)
    # perpendicular distance from the obstacle to the straight-line midpoint
    to_obstacle = obstacle_center - midpoint
    perp_component = to_obstacle - np.dot(to_obstacle, axis) * axis
    needed = obstacle_radius + clearance
    # bump away from the obstacle along `axis`, sized to guarantee clearance
    sign = -1.0 if np.dot(to_obstacle, axis) > 0 else 1.0
    bump = axis * needed * sign
    detour_point = midpoint + bump - perp_component * 0.0  # keep in-plane

    t0 = 0.0
    t1 = t_reach * 0.5
    t2 = t_reach
    t3 = t_reach + t_pause
    t4 = t3 + t_return * 0.5
    t5 = t3 + t_return

    waypoints = [
        (t0, start),
        (t1, detour_point),
        (t2, target),
        (t3, target),
        (t4, detour_point),
        (t5, start),
    ]
    return WaypointPath(waypoints)
