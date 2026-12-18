"""Tests for the analysis half. These must pass on a laptop with no simulator."""

import numpy as np
import pytest

from nearmiss import metrics, perturb
from nearmiss.ladder import default_ladder


class TestAUROC:
    def test_perfect_separation(self):
        assert metrics.auroc([3, 4, 5], [0, 1, 2]) == 1.0

    def test_inverted(self):
        assert metrics.auroc([0, 1, 2], [3, 4, 5]) == 0.0

    def test_all_ties_is_chance(self):
        assert metrics.auroc([1, 1, 1], [1, 1, 1]) == 0.5

    def test_partial_ties(self):
        # one pair tied (counts 0.5), one clean win, one clean loss
        assert metrics.auroc([1, 2], [1, 3]) == pytest.approx(0.375)

    def test_matches_brute_force(self):
        rng = np.random.default_rng(0)
        pos, neg = rng.normal(1, 1, 50), rng.normal(0, 1, 40)
        brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
        assert metrics.auroc(pos, neg) == pytest.approx(brute)

    def test_empty_is_nan(self):
        assert np.isnan(metrics.auroc([], [1, 2]))


class TestMargin:
    def test_standardized_is_cohens_d(self):
        a = np.array([2.0, 2.0, 2.0, 2.0])
        b = np.array([0.0, 0.0, 0.0, 0.0])
        assert np.isinf(metrics.margin(a, b))  # zero pooled variance

    def test_raw(self):
        assert metrics.margin([3, 5], [1, 1], kind="raw") == pytest.approx(3.0)

    def test_sign_follows_direction(self):
        assert metrics.margin([0, 1], [5, 6]) < 0


class TestAsymmetryRatio:
    def test_h1_shape(self):
        """Gross well separated, near-miss barely — the ratio should be large."""
        rng = np.random.default_rng(1)
        s = rng.normal(0.9, 0.05, 200)
        n = rng.normal(0.85, 0.05, 200)  # near-miss looks almost like success
        g = rng.normal(0.2, 0.05, 200)
        assert metrics.asymmetry_ratio(s, n, g) > 5

    def test_no_asymmetry_is_near_one(self):
        rng = np.random.default_rng(2)
        s = rng.normal(1.0, 0.1, 300)
        n = rng.normal(0.5, 0.1, 300)
        assert metrics.asymmetry_ratio(s, n, n) == pytest.approx(1.0, abs=0.15)

    def test_chance_denominator_does_not_divide_by_zero(self):
        s = np.array([1.0, 1.0, 1.0, 1.0])
        assert np.isfinite(metrics.asymmetry_ratio(s, s.copy(), np.zeros(4), kind="raw"))


class TestDiscriminationSlope:
    def test_recovers_known_slope(self):
        m = np.linspace(0, 1, 40)
        fit = metrics.discrimination_slope(m, 0.5 - 0.3 * m, knee=1.0)
        assert fit.slope == pytest.approx(-0.3)

    def test_restricts_to_knee(self):
        """Flat near zero, steep later — the near-zero fit must see the flat part."""
        m = np.linspace(0, 1, 100)
        y = np.where(m < 0.5, 0.9, 0.9 - 1.5 * (m - 0.5))
        assert metrics.discrimination_slope(m, y, knee=0.4).slope == pytest.approx(0.0, abs=1e-6)
        assert metrics.discrimination_slope(m, y, knee=1.0).slope < -0.3

    def test_widens_when_too_few_points(self):
        m = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        fit = metrics.discrimination_slope(m, m * 2, knee=0.05, min_points=4)
        assert fit.n_points >= 4


class TestBootstrap:
    def test_ci_brackets_point_estimate(self):
        rng = np.random.default_rng(3)
        pos, neg = rng.normal(1, 1, 100), rng.normal(0, 1, 100)
        point, lo, hi = metrics.bootstrap_ci(metrics.auroc, pos, neg, n_boot=400)
        assert lo <= point <= hi

    def test_paired_requires_equal_lengths(self):
        with pytest.raises(ValueError):
            metrics.bootstrap_ci(metrics.auroc, np.zeros(5), np.zeros(4), paired=True, n_boot=10)

    def test_wider_ci_with_less_data(self):
        rng = np.random.default_rng(4)
        big = metrics.bootstrap_ci(metrics.auroc, rng.normal(1, 1, 400), rng.normal(0, 1, 400), n_boot=400)
        small = metrics.bootstrap_ci(metrics.auroc, rng.normal(1, 1, 15), rng.normal(0, 1, 15), n_boot=400)
        assert (small[2] - small[1]) > (big[2] - big[1])


class TestH2:
    def test_appearance_driven_score_detected(self):
        """Score tracks visual distance and ignores outcome -> H2 confirmed."""
        rng = np.random.default_rng(5)
        vis = rng.normal(0, 1, 300)
        outcome = rng.integers(0, 2, 300).astype(float)
        score = 0.9 * vis + 0.01 * outcome + rng.normal(0, 0.1, 300)
        r = metrics.h2_regression(score, vis, outcome)
        assert r.appearance_dominates
        assert r.partial_r2_visual > 0.5

    def test_outcome_driven_score_rejects_h2(self):
        rng = np.random.default_rng(6)
        vis = rng.normal(0, 1, 300)
        outcome = rng.integers(0, 2, 300).astype(float)
        score = 0.02 * vis + 2.0 * outcome + rng.normal(0, 0.1, 300)
        assert not metrics.h2_regression(score, vis, outcome).appearance_dominates

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            metrics.h2_regression([1, 2, 3], [1, 2], [1, 2, 3])


class TestH3:
    def test_double_dissociation_verdict(self):
        gain = np.linspace(0, 1, 16)
        near = gain + np.random.default_rng(7).normal(0, 0.02, 16)
        overall = np.random.default_rng(2).normal(0, 1, 16)  # rho ~ 0.04
        res = metrics.double_dissociation(gain, near, overall, n_boot=500)
        assert res.verdict(predict_min=0.6, flat_max=0.3) == "double dissociation"

    def test_both_predict_is_not_a_contribution(self):
        gain = np.linspace(0, 1, 16)
        res = metrics.double_dissociation(gain, gain, gain, n_boot=500)
        assert "no contribution" in res.verdict(predict_min=0.6, flat_max=0.3)

    def test_flat_arm_needs_ci_to_contain_zero(self):
        """A moderate-but-real slope must not pass as flat just by sitting under
        the threshold — the CI has to bracket zero too."""
        gain = np.linspace(0, 1, 30)
        near = gain + np.random.default_rng(20).normal(0, 0.02, 30)
        overall = gain + np.random.default_rng(21).normal(0, 0.35, 30)
        res = metrics.double_dissociation(gain, near, overall, n_boot=1000)
        assert res.ci_overall is not None and res.ci_overall[0] > 0
        assert res.verdict(predict_min=0.6, flat_max=0.95) != "double dissociation"

    def test_warns_below_ladder_size(self):
        """§4.3: a correlation on five points is dismissed in one sentence."""
        with pytest.warns(UserWarning, match="15-20"):
            metrics.double_dissociation(np.arange(5), np.arange(5), np.arange(5), n_boot=0)

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            metrics.double_dissociation(np.arange(5), np.arange(5), np.arange(4), n_boot=0)

    def test_flat_arm_is_underpowered_at_proposed_ladder_size(self):
        """The reason the CI check above exists.

        §4.3 proposes 15-20 variants. At 16, a predictor with genuinely zero
        signal exceeds |rho|=0.3 about a quarter of the time, so a point-estimate
        threshold would call a real dissociation "both predict" far too often.
        """
        assert metrics.flat_arm_power(16, flat_max=0.3, n_sim=4000) > 0.15
        assert metrics.flat_arm_power(40, flat_max=0.3, n_sim=4000) < 0.12

    def test_spearman_is_rank_based(self):
        x = np.arange(10)
        assert metrics.spearman(x, np.exp(x)) == pytest.approx(1.0)


class TestLadder:
    def test_size_meets_spec(self):
        """§4.3 calls for 15-20 variants; expect ~15 usable."""
        assert 15 <= len(default_ladder()) <= 22

    def test_variant_ids_unique(self):
        ids = [v.variant_id for v in default_ladder()]
        assert len(ids) == len(set(ids))

    def test_has_heuristic_floor(self):
        assert any(v.backend == "embedding" for v in default_ladder())

    def test_has_degraded_rungs(self):
        v = default_ladder()
        assert any(x.shuffle_frames for x in v)
        assert any(x.resolution is not None for x in v)

    def test_cache_key_ignores_cosmetic_fields(self):
        a = default_ladder()[0]
        b = type(a)(**{**a.__dict__, "variant_id": "renamed", "notes": "different"})
        assert a.cache_key_parts == b.cache_key_parts


class TestPerturbations:
    def test_every_perturbation_has_a_grid_starting_at_zero(self):
        for kind in perturb.PERTURBATIONS:
            grid = perturb.MAGNITUDE_GRIDS[kind]
            assert grid[0] == 0.0, f"{kind} grid must include the identity"
            assert len(grid) == 12

    def test_sweep_includes_identity(self):
        s = perturb.sweep("terminal_offset")
        assert s[0].is_identity and len(s) == 12

    def test_unknown_kind_raises(self):
        with pytest.raises(KeyError):
            perturb.sweep("nope")

    def test_identity_reproduces_parent(self):
        class R:
            actions = np.random.default_rng(9).normal(0, 1, (50, 7))
            ee_path = np.random.default_rng(10).normal(0, 1, (50, 3))

        r = R()
        assert perturb.check_identity(r, "terminal_offset")
        assert perturb.check_identity(r, "early_termination")
        assert perturb.check_identity(r, "release_height")

    def test_offset_ramps_rather_than_steps(self):
        """A step change leaves a velocity signature — §10 failure mode 3."""

        class R:
            actions = np.zeros((100, 7))
            ee_path = np.zeros((100, 3))

        out = perturb.terminal_position_offset(R(), 0.05)
        deltas = np.abs(np.diff(out[:, 0]))
        assert deltas.max() < 0.05, "offset applied as a step, not a ramp"

    def test_truncation_shortens(self):
        class R:
            actions = np.zeros((100, 7))
            ee_path = np.zeros((100, 3))

        assert len(perturb.premature_termination(R(), 0.2)) == 80


class TestDivergence:
    def test_dtw_zero_for_identical_paths(self):
        from nearmiss import divergence

        p = np.random.default_rng(11).normal(0, 1, (20, 3))
        assert divergence.dtw_distance(p, p) == pytest.approx(0.0, abs=1e-9)

    def test_dtw_symmetric(self):
        from nearmiss import divergence

        rng = np.random.default_rng(12)
        a, b = rng.normal(0, 1, (15, 3)), rng.normal(0, 1, (18, 3))
        assert divergence.dtw_distance(a, b) == pytest.approx(divergence.dtw_distance(b, a))

    def test_stratify_drops_the_middle_band(self):
        from nearmiss import divergence

        labels = divergence.stratify(np.linspace(0, 1, 100))
        assert set(labels) == {"N", "G", ""}
        assert (labels == "").sum() > 0
