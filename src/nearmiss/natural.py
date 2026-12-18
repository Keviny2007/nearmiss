"""Banding naturally-arising failures by task progress (§4.1b, Amendment 4).

A scripted failure carries its own magnitude: we chose how far to truncate, so
we know it. A policy rollout does not. It stopped somewhere, and how far it got
has to be recovered from the trajectory itself.

Amendment 4 fixes the recovery: DTW-align the failed rollout's end-effector path
to the matched successful demonstration and take the demo-timeline index the
rollout reached. Expressed as the fraction of the episode *not* completed, that
is the same quantity `perturb.early_termination` varies, which is what makes the
natural and scripted arms comparable rather than merely adjacent.

    Why not plain DTW. Standard DTW constrains both endpoints to match, so the
    rollout's last frame always aligns to the demo's last frame and progress
    comes out 1.0 for every trajectory, including one that never left the start
    position. The endpoint constraint is exactly the assumption being tested and
    it silently returns the answer "everyone finished". This module uses
    open-end DTW, which aligns the rollout to the best-fitting *prefix* of the
    demo and reports which prefix that was.

Why not object displacement, which was the original plan: on `libero_10` it is
measurable for 3 of 6 round-1 tasks (45% of trajectories), because goals like
"turn on the stove" place no object anywhere. It survives as a secondary cut in
`bands_from_displacement` for the subset that supports it.

Everything here is a pure function of arrays. The simulator half lives in
`envs.libero`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Amendment 4 §4: the scripted arm's bands, reused verbatim so the two arms are
# banded identically. Changing these changes both arms or neither.
NEAR_MULT = 1.35
GROSS_MULT = 2.5


@dataclass(frozen=True)
class Progress:
    """How far a rollout got, and whether that number is usable.

    `fraction` is in [0, 1] along the demonstration's timeline. `magnitude` is
    `1 - fraction`, the fraction of the episode left undone, which is the axis
    the scripted structural family varies and therefore the one the bands are
    expressed in.
    """

    fraction: float
    magnitude: float
    excluded: str | None = None

    @property
    def usable(self) -> bool:
        return self.excluded is None


def _pairwise_sq(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance between every pair of points."""
    diff = a[:, None, :] - b[None, :, :]
    return np.einsum("ijk,ijk->ij", diff, diff)


def open_end_dtw_prefix(rollout: np.ndarray, demo: np.ndarray) -> int:
    """Which prefix of `demo` the `rollout` best corresponds to.

    Returns the prefix length k in 1..len(demo) minimising the *length-normalised*
    accumulated DTW cost of aligning the whole rollout to `demo[:k]`.

    The normalisation is load-bearing. Accumulated cost grows monotonically with
    k, so an unnormalised argmin always returns k = 1 and reports that every
    rollout achieved nothing. Dividing by the alignment-path length (n + k) is
    the standard correction and makes the criterion comparable across prefixes.

    One DTW pass suffices: row n of the accumulated cost matrix holds
    DTW(rollout, demo[:k]) for every k simultaneously, so this costs no more than
    a single full alignment.
    """
    rollout = np.asarray(rollout, dtype=float)
    demo = np.asarray(demo, dtype=float)
    n, m = len(rollout), len(demo)
    if n == 0 or m == 0:
        raise ValueError("empty path")

    local = _pairwise_sq(rollout, demo)
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        prev, cur = acc[i - 1], acc[i]
        li = local[i - 1]
        for j in range(1, m + 1):
            cur[j] = li[j - 1] + min(prev[j], cur[j - 1], prev[j - 1])

    k = np.arange(1, m + 1)
    normalised = acc[n, 1:] / (n + k)
    return int(np.argmin(normalised)) + 1


def progress_of(rollout_ee: np.ndarray, demo_ee: np.ndarray,
                min_steps: int = 2, min_path_m: float = 1e-3) -> Progress:
    """Fraction of the demonstration's timeline a failed rollout reached.

    The Amendment 4 §5 filter is applied here rather than by the caller, so that
    a rollout can never be silently banded on a progress number that should not
    have been computed. Exclusions are named, not boolean, because the per-task
    breakdown of *why* rollouts drop out is itself reported: it states what share
    of a real policy's failures the scripted families do not resemble.
    """
    rollout_ee = np.asarray(rollout_ee, dtype=float)
    demo_ee = np.asarray(demo_ee, dtype=float)

    if rollout_ee.ndim != 2 or len(rollout_ee) < min_steps:
        return Progress(float("nan"), float("nan"), "no_path")
    if demo_ee.ndim != 2 or len(demo_ee) < min_steps:
        return Progress(float("nan"), float("nan"), "no_reference")
    if not np.isfinite(rollout_ee).all():
        return Progress(float("nan"), float("nan"), "non_finite")

    travelled = float(np.abs(np.diff(rollout_ee, axis=0)).sum())
    if travelled < min_path_m:
        # Errored out, or sat still for the whole episode. Aligning this to a
        # demo returns a number, and the number is meaningless.
        return Progress(float("nan"), float("nan"), "no_motion")

    k = open_end_dtw_prefix(rollout_ee, demo_ee)
    fraction = k / len(demo_ee)
    return Progress(fraction=fraction, magnitude=1.0 - fraction)


def band_of(magnitude: float, boundary: float,
            near_mult: float = NEAR_MULT, gross_mult: float = GROSS_MULT) -> str | None:
    """Label a failure `near` / `gross` / None against its instance's boundary.

    `boundary` is the smallest truncation magnitude that flips this instance's
    predicate, already bisected by the scripted arm. Bands are multiples of it,
    so "near-miss" means the same thing here as everywhere else in the project:
    close to *this instance's* predicate boundary, not close in absolute terms.

    The gap between the two multiples is deliberate. Returning None for the
    middle keeps the bands disjoint, which every downstream AUROC assumes.
    """
    if not np.isfinite(magnitude) or not np.isfinite(boundary) or boundary <= 0:
        return None
    ratio = magnitude / boundary
    if ratio <= near_mult:
        return "near"
    if ratio >= gross_mult:
        return "gross"
    return None


def bands_from_displacement(offset_m: float, boundary_m: float,
                            near_mult: float = NEAR_MULT,
                            gross_mult: float = GROSS_MULT) -> str | None:
    """Secondary cut (Amendment 4 §4): band on object-to-goal displacement.

    Applicable only where the goal places an object, which on `libero_10` is a
    minority of tasks. Identical band logic, different axis — reported alongside
    the progress bands as a robustness check, never pooled with them.
    """
    return band_of(offset_m, boundary_m, near_mult, gross_mult)
