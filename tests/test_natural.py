"""Known-answer tests for the natural-failure banding (§4.1b, Amendment 4).

Every test here plants a trajectory whose true progress is known by construction
and requires the estimator to recover it. The null is planted too: a rollout that
never moves must be excluded rather than assigned a plausible-looking number.

The failure this file exists to catch is the one described in `natural.py`'s
docstring — plain DTW forces both endpoints to match, so every rollout scores
progress 1.0 and the arm reports that policies always finish. That bug produces
no error, no warning, and a completely ordinary-looking set of bands.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nearmiss.natural import (  # noqa: E402
    GROSS_MULT,
    NEAR_MULT,
    band_of,
    open_end_dtw_prefix,
    progress_of,
)


def _demo_path(n: int = 120, seed: int = 0) -> np.ndarray:
    """A smooth 3-D reach-and-place path, standing in for an end-effector track."""
    t = np.linspace(0.0, 1.0, n)
    return np.stack([
        0.3 * np.sin(np.pi * t),
        0.2 * t,
        0.1 + 0.15 * np.sin(2 * np.pi * t) * (1 - t),
    ], axis=1)


class TestProgressRecovery:
    """Truncate a demo at a known point; the estimator must find that point."""

    @pytest.mark.parametrize("true_frac", [0.25, 0.4, 0.6, 0.75, 0.9])
    def test_recovers_planted_truncation(self, true_frac):
        demo = _demo_path()
        cut = int(round(true_frac * len(demo)))
        rollout = demo[:cut]

        p = progress_of(rollout, demo)
        assert p.usable
        assert p.fraction == pytest.approx(true_frac, abs=0.06), (
            f"planted {true_frac}, recovered {p.fraction}"
        )
        assert p.magnitude == pytest.approx(1.0 - p.fraction)

    def test_endpoint_constraint_bug_would_fail_this(self):
        """The regression guard: an early stop must NOT read as complete.

        Plain DTW returns 1.0 here for every input. If this assertion ever
        passes trivially, open-end alignment has been replaced by ordinary DTW
        and the whole arm silently reports that policies always finish.
        """
        demo = _demo_path()
        rollout = demo[: len(demo) // 3]
        p = progress_of(rollout, demo)
        assert p.fraction < 0.55, f"early stop read as {p.fraction:.3f} progress"

    def test_full_completion_reads_as_complete(self):
        demo = _demo_path()
        p = progress_of(demo.copy(), demo)
        assert p.usable
        assert p.fraction > 0.9

    def test_robust_to_execution_noise(self):
        """A policy does not track the demo exactly; recovery must survive that."""
        rng = np.random.default_rng(7)
        demo = _demo_path()
        cut = int(0.6 * len(demo))
        rollout = demo[:cut] + rng.normal(0, 0.004, size=(cut, 3))

        p = progress_of(rollout, demo)
        assert p.fraction == pytest.approx(0.6, abs=0.1)

    def test_slower_execution_does_not_inflate_progress(self):
        """Same path, twice the timesteps: progress is about distance, not steps."""
        demo = _demo_path()
        cut = int(0.5 * len(demo))
        slow = np.repeat(demo[:cut], 2, axis=0)

        p = progress_of(slow, demo)
        assert p.fraction == pytest.approx(0.5, abs=0.1)


class TestFilter:
    """Amendment 4 §5. Exclusions are named, and the null is planted."""

    def test_motionless_rollout_is_excluded_not_banded(self):
        demo = _demo_path()
        stuck = np.repeat(demo[:1], 40, axis=0)
        p = progress_of(stuck, demo)
        assert not p.usable
        assert p.excluded == "no_motion"

    def test_empty_and_short_paths_excluded(self):
        demo = _demo_path()
        assert progress_of(np.empty((0, 3)), demo).excluded == "no_path"
        assert progress_of(demo[:1], demo).excluded == "no_path"

    def test_missing_reference_excluded(self):
        assert progress_of(_demo_path(), np.empty((0, 3))).excluded == "no_reference"

    def test_non_finite_excluded(self):
        demo = _demo_path()
        bad = demo[:60].copy()
        bad[10, 1] = np.nan
        assert progress_of(bad, demo).excluded == "non_finite"

    def test_excluded_progress_cannot_be_banded(self):
        """An excluded rollout must not acquire a band by accident."""
        demo = _demo_path()
        p = progress_of(np.repeat(demo[:1], 30, axis=0), demo)
        assert band_of(p.magnitude, 0.2) is None


class TestBands:
    def test_near_gross_and_the_gap(self):
        b = 0.2
        assert band_of(b * 1.0, b) == "near"
        assert band_of(b * NEAR_MULT, b) == "near"
        assert band_of(b * GROSS_MULT, b) == "gross"
        assert band_of(b * 4.0, b) == "gross"
        # Strictly between the multiples: unassigned, so the bands stay disjoint.
        assert band_of(b * 1.9, b) is None

    def test_bands_share_no_trajectories(self):
        b = 0.15
        mags = np.linspace(0.0, 1.0, 400)
        near = {m for m in mags if band_of(m, b) == "near"}
        gross = {m for m in mags if band_of(m, b) == "gross"}
        assert near and gross
        assert not (near & gross)

    def test_boundary_is_per_instance_not_absolute(self):
        """The same magnitude is near for a loose predicate and gross for a tight one."""
        assert band_of(0.30, 0.25) == "near"
        assert band_of(0.30, 0.10) == "gross"

    def test_degenerate_boundary_returns_none(self):
        assert band_of(0.3, 0.0) is None
        assert band_of(0.3, float("nan")) is None
        assert band_of(float("nan"), 0.2) is None


class TestPrefixPrimitive:
    def test_prefix_is_within_range(self):
        demo = _demo_path(60)
        for cut in (5, 20, 45, 60):
            k = open_end_dtw_prefix(demo[:cut], demo)
            assert 1 <= k <= len(demo)

    def test_normalisation_prevents_collapse_to_one(self):
        """Without length normalisation argmin returns k=1 for every input."""
        demo = _demo_path(80)
        ks = [open_end_dtw_prefix(demo[:c], demo) for c in (20, 40, 60, 80)]
        assert ks == sorted(ks)
        assert ks[0] > 1, "collapsed to the trivial prefix — normalisation is missing"

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            open_end_dtw_prefix(np.empty((0, 3)), _demo_path())
