"""Fuzzy Logic role-arbitration module (paper Sec. II-D, eq. 27-32).

The paper does not publish the exact membership-function breakpoints (they
are only shown as figures), so this module implements a transparent,
hand-built Mamdani system with the same *structure* described in the text:
four safety/task indices (manipulability, obstacle distance, workspace
margin, target distance) each fuzzified into a "danger" and "safe" set,
combined with OR-rules into three output buckets (low / shared / high),
and defuzzified with a weighted average (Sugeno-style, equivalent to the
centroid of symmetric triangular outputs).

Thresholds are exposed as constructor arguments so they can be calibrated
against the actual robot's manipulability/workspace numbers.
"""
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


def _triangle(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    if x <= b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


class FuzzyArbitration:
    """Computes the Role-Arbitration weight alpha in [0, 1] from four indices.

    alpha ~ 0   -> non-cooperative game, robot takes the lead (danger)
    alpha ~ 1   -> cooperative game, human leads (safe, far from target)
    alpha ~ 0.5 -> cooperative game, shared/balanced effort
    """

    def __init__(
        self,
        mu_thresh=(0.03, 0.08),        # manipulability index: low -> fine
        obstacle_thresh=(0.08, 0.20),  # meters: low -> ok
        workspace_thresh=(0.05, 0.15), # meters margin to boundary: close -> far
        target_thresh=(0.03, 0.08, 0.20, 0.35),  # meters: close/medium/far breakpoints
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
            mu_low=mu_low, mu_fine=mu_fine,
            do_low=do_low, do_ok=do_ok,
            dws_close=dws_close, dws_far=dws_far,
            dtrg_close=dtrg_close, dtrg_medium=dtrg_medium, dtrg_far=dtrg_far,
        )

    def compute_alpha(self, mu, do, dws, dtrg):
        """Implements the rule base of eq. (32), safety-conservative reading.

        The paper's text (extracted from a figure/stacked-equation and
        likely OCR-imperfect) literally shows "or" joining every antecedent
        in every rule, including the "safe" rules. Taken completely
        literally that would make the "high"/"shared" buckets fire almost
        unconditionally (any single safe indicator is enough), which
        contradicts the paper's own plots showing alpha drop sharply and
        specifically near danger. The behaviorally consistent reading -
        also standard for safety fuzzy controllers - is: ANY single danger
        indicator pulls alpha low (OR, matching the paper's "low" rules
        exactly), but alpha only rises when ALL indices are simultaneously
        safe (AND), split into "high"/"shared" by target distance. The exact
        membership-function breakpoints are only shown as a figure in the
        paper and are re-derived here (not literally recovered).
        """
        m = self.memberships(mu, do, dws, dtrg)

        # Any single danger indicator pulls alpha low (robot takes the lead).
        rule_low = max(
            m["mu_low"], m["do_low"], m["dws_close"], m["dtrg_close"]
        )
        # All indices safe and still far from the target -> alpha high.
        rule_high = min(m["mu_fine"], m["do_ok"], m["dws_far"], m["dtrg_far"])
        # All indices safe but approaching the target -> alpha shared.
        rule_shared = min(m["mu_fine"], m["do_ok"], m["dws_far"], m["dtrg_medium"])

        weights = np.array([rule_low, rule_shared, rule_high])
        centers = np.array([0.1, 0.5, 0.9])

        total = weights.sum()
        if total < 1e-9:
            return 0.5
        alpha = float((weights * centers).sum() / total)
        return float(np.clip(alpha, 0.0, 1.0))
