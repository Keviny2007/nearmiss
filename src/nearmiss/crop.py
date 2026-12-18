"""Goal-region crops — the ladder's second dimension (H3).

Why this module exists. The first ladder (17 rungs) could not test H3 because
every rung was a *global* degradation of one model family: shuffle, low-res,
fewer frames, smaller model. Each lowers near-miss and gross-failure
discrimination together, so the two predictors ranked identically
(rho = 0.936) and no amount of extra rungs on those axes can separate them —
Spearman sees rank, not rate. Testing H3 needs scorers that sit at *different
points* in the (near_auroc, gross_auroc) plane, not further down the same line.

A crop is such an axis, and the reason is geometric rather than empirical. Score
an episode by how much its final frame differs from a goal image, restricted to
a window of side `s` around the goal region:

  * A near-miss displaces the object by ~3 cm. Inside a tight window that is a
    large fraction of the visible area, so the difference is large.
  * A gross failure displaces it by ~12 cm. Once the displacement exceeds the
    window, the object has left the crop entirely and the difference *saturates*
    — it cannot grow further.

Tightening the crop therefore compresses the gross-vs-near gap while leaving
near-miss sensitivity intact. Full-frame scorers sit at one end of that axis,
tight crops at the other, and the two ends move near and gross discrimination by
different amounts. `tests/test_crop.py` verifies the saturation claim on
synthetic scenes where the answer is known by construction, and it has already
paid for itself: the first version of this module centred the window on the
centroid of *all* change, which spans the pick origin as well as the place
destination. At frac = 0.25 that box excluded the goal entirely and near-miss
sensitivity collapsed to 0.04 — a rung that would have looked like just another
global degradation, for real GPU hours, with nothing to distinguish it.

**Locating the goal without labels.** The origin is the one thing every
trajectory of an instance shares: the object always starts in the same place, so
the "object left here" blob appears in every trajectory's change mask. Where the
object *ends* varies — that is the whole perturbation design. So the region that
changed in the instance's success but is *not* common to its siblings is the
goal. This uses only frames, never the success flag, and gives one box per
instance.

**The box must not encode the outcome.** It is computed once per instance and
applied unchanged to every trajectory of that instance. Deriving it
per-trajectory would centre the window on wherever the object actually ended up,
which both leaks the label and destroys the displacement signal the score is
supposed to read. Because the box is constant within an instance, it cannot
carry information about how any individual trajectory turned out.

This is still privileged information — it tells the scorer where in the image the
task happens — in the same way the goal image already is. Rungs that use it are
labelled goal-conditioned and reported as such; they are a legitimate class of
reward model, not a baseline pretending to be unaided.
"""

from __future__ import annotations

import numpy as np

Box = tuple[int, int, int, int]
"""(y0, y1, x0, x1), half-open, in pixels."""

MIN_GOAL_PIXELS = 12
"""Below this the goal blob is too small to trust, and the full change mask is
used instead. Silently centring on a handful of stray pixels would produce a
plausible box in the wrong place — the failure mode this module already had
once."""


def change_mask(first: np.ndarray, last: np.ndarray, q: float = 97.0) -> np.ndarray:
    """Pixels in the top `100 - q` percent of absolute change between two frames.

    Summed over colour channels. Covers both ends of the motion — the place the
    object left and the place it arrived; `goal_mask` separates them.
    """
    if first.shape != last.shape:
        raise ValueError(f"frame shape mismatch: {first.shape} vs {last.shape}")
    d = np.abs(last.astype(np.int32) - first.astype(np.int32)).sum(axis=-1)
    mask = d > np.percentile(d, q)
    if not mask.any():  # a static episode; fall back to the whole frame
        mask = np.ones(d.shape, dtype=bool)
    return mask


def goal_mask(
    success_endpoints: tuple[np.ndarray, np.ndarray],
    sibling_endpoints: list[tuple[np.ndarray, np.ndarray]],
    q: float = 97.0,
    common_frac: float = 0.8,
) -> np.ndarray:
    """Where the object ended up in the success, found by elimination.

    `success_endpoints` is (first, last) for the instance's unperturbed success;
    `sibling_endpoints` the same for its other trajectories. Any region that
    changed in nearly every sibling is the shared pick origin and is removed;
    what remains in the success mask is the goal.

    Falls back to the full success change mask when the siblings do not isolate
    anything — better a wide box than a confidently wrong narrow one.
    """
    m = change_mask(*success_endpoints, q=q)
    if not sibling_endpoints:
        return m
    stack = np.stack([change_mask(a, b, q=q) for a, b in sibling_endpoints])
    common = stack.mean(axis=0) >= common_frac
    goal = m & ~common
    return goal if goal.sum() >= MIN_GOAL_PIXELS else m


def box_from_mask(mask: np.ndarray, frac: float) -> Box:
    """Square window of side `frac * min(H, W)` centred on the mask's centroid.

    Clipped to stay inside the image, so the centre slides rather than the size
    shrinking — a crop axis whose rungs saw different numbers of pixels would
    confound "tighter window" with "less input".
    """
    if not 0 < frac <= 1:
        raise ValueError(f"frac must be in (0, 1], got {frac}")
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
    h, w = mask.shape
    side = max(1, int(round(frac * min(h, w))))
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        cy, cx = h // 2, w // 2
    else:
        cy, cx = int(round(ys.mean())), int(round(xs.mean()))
    y0 = min(max(cy - side // 2, 0), h - side)
    x0 = min(max(cx - side // 2, 0), w - side)
    return (y0, y0 + side, x0, x0 + side)


def goal_box(
    success_frames: np.ndarray,
    sibling_frames: list[np.ndarray],
    frac: float,
    q: float = 97.0,
) -> Box:
    """The crop window for one instance. Pass the S trajectory and its siblings.

    The resulting box is applied to *every* trajectory of the instance — see the
    module docstring on why it must not be recomputed per trajectory.
    """
    if len(success_frames) < 2:
        raise ValueError("need at least two frames to locate the goal region")
    sibs = [(f[0], f[-1]) for f in sibling_frames if len(f) >= 2]
    return box_from_mask(goal_mask((success_frames[0], success_frames[-1]), sibs, q=q), frac)


def apply_box(images: np.ndarray, box: Box | None) -> np.ndarray:
    """Crop one image (H, W, C) or a stack (N, H, W, C). `None` is a no-op."""
    if box is None:
        return images
    y0, y1, x0, x1 = box
    return images[..., y0:y1, x0:x1, :]
