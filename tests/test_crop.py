"""Known-answer tests for the crop ladder axis.

The crop rungs exist because of a geometric argument — a tight window saturates
on large displacements while staying sensitive to small ones, so it trades gross
discrimination for near-miss discrimination and moves the ladder off the single
degradation line that made H3 untestable. That argument is the reason to spend
GPU hours, so it is checked here on synthetic scenes whose answer is known by
construction, before any of it touches real trajectories.

Same discipline as tests/test_h2.py and tests/test_h3.py: simulate a system
whose behaviour is known, and require the code to recover it. It has already
earned its keep once — see TestSaturation.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nearmiss.crop import (  # noqa: E402
    apply_box,
    box_from_mask,
    change_mask,
    goal_box,
    goal_mask,
)

H = W = 96
OBJ = 10          # side of the manipulated object, in pixels
ORIGIN = (20, 20)  # where the object starts — shared by every trajectory
GOAL = (60, 60)    # where it ends in the success
BG = (np.random.default_rng(7).integers(0, 90, (H, W, 3))).astype(np.uint8)


def scene(pos):
    """The fixed background with one bright square at `pos` (top-left corner)."""
    img = BG.copy()
    y, x = (int(np.clip(v, 0, lim - OBJ)) for v, lim in zip(pos, (H, W)))
    img[y : y + OBJ, x : x + OBJ] = 255
    return img


def episode(end, start=ORIGIN):
    return np.stack([scene(start), scene(end)])


def diff(a, b, box):
    """Mean absolute difference inside the window — a stand-in for embedding
    distance with the same saturation behaviour and no model in the loop."""
    ca, cb = apply_box(a, box), apply_box(b, box)
    return float(np.abs(ca.astype(np.int32) - cb.astype(np.int32)).mean())


def instance(ends=((66, 60), (60, 78), (30, 84), (78, 24))):
    """A success plus siblings that end in scattered places, as the perturbation
    sweep produces."""
    return episode(GOAL), [episode(e) for e in ends]


class TestChangeMask:
    def test_finds_both_ends_of_the_motion(self):
        m = change_mask(scene(ORIGIN), scene(GOAL))
        assert m[20:30, 20:30].any(), "the place the object left must count as change"
        assert m[60:70, 60:70].any(), "so must the place it arrived"

    def test_static_episode_falls_back_to_whole_frame(self):
        """A degenerate episode must not produce an empty mask and a downstream
        crash; it should degrade to the full frame."""
        s = scene((30, 30))
        assert change_mask(s, s.copy()).all()

    def test_rejects_mismatched_shapes(self):
        with pytest.raises(ValueError):
            change_mask(np.zeros((4, 4, 3), np.uint8), np.zeros((5, 5, 3), np.uint8))


class TestGoalMask:
    def test_eliminates_the_shared_origin(self):
        """The load-bearing trick: the origin is common to every trajectory of
        the instance, the destination is not."""
        succ, sibs = instance()
        g = goal_mask((succ[0], succ[-1]), [(s[0], s[-1]) for s in sibs])
        assert g[60:70, 60:70].any(), "the goal region must survive elimination"
        assert not g[20:30, 20:30].any(), "the shared origin must be eliminated"

    def test_uses_no_success_flag(self):
        """Documents the design constraint rather than the implementation: the
        signature accepts frames only, so a label cannot reach it."""
        succ, sibs = instance()
        g = goal_mask((succ[0], succ[-1]), [(s[0], s[-1]) for s in sibs])
        assert g.dtype == bool and g.shape == (H, W)

    def test_falls_back_when_siblings_isolate_nothing(self):
        """Siblings that all end exactly where the success does would eliminate
        the goal too. A wide box is the right failure — a confidently narrow box
        in the wrong place is not."""
        succ, _ = instance()
        sibs = [(succ[0], succ[-1]) for _ in range(4)]
        g = goal_mask((succ[0], succ[-1]), sibs)
        assert g[20:30, 20:30].any() and g[60:70, 60:70].any(), "should be the full change mask"

    def test_no_siblings_is_the_full_change_mask(self):
        succ, _ = instance()
        g = goal_mask((succ[0], succ[-1]), [])
        assert np.array_equal(g, change_mask(succ[0], succ[-1]))


class TestBoxFromMask:
    def test_side_is_the_requested_fraction(self):
        m = np.zeros((H, W), bool)
        m[40:50, 40:50] = True
        for frac in (1.0, 0.5, 0.25):
            y0, y1, x0, x1 = box_from_mask(m, frac)
            assert y1 - y0 == x1 - x0 == round(frac * H)

    def test_clipping_moves_the_box_without_shrinking_it(self):
        """A rung whose window is smaller than requested would confound 'tighter
        crop' with 'fewer pixels seen', so clipping must slide the box."""
        m = np.zeros((H, W), bool)
        m[0:4, 0:4] = True  # centroid in the corner
        y0, y1, x0, x1 = box_from_mask(m, 0.5)
        assert (y1 - y0, x1 - x0) == (48, 48)
        assert y0 >= 0 and x0 >= 0 and y1 <= H and x1 <= W

    def test_centres_on_the_centroid(self):
        m = np.zeros((H, W), bool)
        m[60:70, 20:30] = True
        y0, y1, x0, x1 = box_from_mask(m, 0.25)
        assert abs((y0 + y1) / 2 - 65) <= 1 and abs((x0 + x1) / 2 - 25) <= 1

    @pytest.mark.parametrize("frac", [0.0, -0.1, 1.5])
    def test_rejects_bad_fractions(self, frac):
        with pytest.raises(ValueError):
            box_from_mask(np.ones((H, W), bool), frac)


class TestGoalBox:
    def test_contains_the_goal_even_when_tight(self):
        """The bug this file caught: centred on all change, frac=0.25 excluded
        the goal entirely and the near-miss signal went to zero."""
        succ, sibs = instance()
        for frac in (1.0, 0.6, 0.4, 0.25):
            y0, y1, x0, x1 = goal_box(succ, sibs, frac=frac)
            assert y0 <= GOAL[0] < y1 and x0 <= GOAL[1] < x1, f"goal outside box at frac={frac}"

    def test_is_identical_for_every_trajectory_of_an_instance(self):
        """The whole design rests on this: one box per instance, reused, so it
        cannot carry information about how any trajectory turned out."""
        succ, sibs = instance()
        box = goal_box(succ, sibs, frac=0.4)
        assert goal_box(succ, sibs, frac=0.4) == box, "must be deterministic"
        for end in ((66, 60), (60, 78), (14, 14)):
            assert apply_box(episode(end), box).shape == apply_box(succ, box).shape

    def test_needs_more_than_one_frame(self):
        with pytest.raises(ValueError):
            goal_box(np.zeros((1, H, W, 3), np.uint8), [], 0.5)


class TestSaturation:
    """The load-bearing claim: tightening the crop compresses the gross-failure
    advantage over near-misses. This is what buys H3 a second ladder dimension,
    and it is the only reason these rungs are worth GPU time.
    """

    NEAR = 6    # px displacement of a near-miss
    GROSS = 30  # px displacement of a gross failure

    def _gap(self, frac):
        """(gross - near, near) difference-from-goal, meaned over displacement
        directions — the real perturbation pushes the object an arbitrary way,
        and a window only saturates on the displacements that leave it."""
        succ, sibs = instance()
        box = goal_box(succ, sibs, frac=frac)
        goal_img = succ[-1]
        near, gross = [], []
        for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            dy, dx = np.sin(ang), np.cos(ang)
            for d, out in ((self.NEAR, near), (self.GROSS, gross)):
                out.append(diff(scene((GOAL[0] + d * dy, GOAL[1] + d * dx)), goal_img, box))
        return float(np.mean(gross) - np.mean(near)), float(np.mean(near))

    def test_full_frame_favours_gross_failures(self):
        """The baseline being escaped: with the whole image in view a gross
        failure looks far more wrong than a near-miss. That ordering is exactly
        what makes near_auroc and gross_auroc move together."""
        gap, near = self._gap(1.0)
        assert gap > 0 and gap / near > 0.3

    def test_tight_crop_compresses_the_gap(self):
        wide_gap, wide_near = self._gap(1.0)
        tight_gap, tight_near = self._gap(0.25)
        assert tight_gap / tight_near < wide_gap / wide_near, (
            "a tight window must shrink the gross advantage — this is the entire "
            "reason the crop axis is expected to decorrelate the two predictors"
        )

    def test_near_miss_sensitivity_survives(self):
        """Compression must come from gross saturating, not from the crop
        destroying the signal altogether. A window that cannot see a near-miss is
        just another global degradation and buys nothing."""
        _, tight_near = self._gap(0.25)
        _, wide_near = self._gap(1.0)
        assert tight_near > wide_near, "a tighter window should if anything sharpen near-misses"

    def test_compression_is_monotone_in_crop_size(self):
        ratios = [self._gap(f)[0] / self._gap(f)[1] for f in (1.0, 0.6, 0.4, 0.25)]
        assert ratios == sorted(ratios, reverse=True), f"expected monotone decrease, got {ratios}"
