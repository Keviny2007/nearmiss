"""Known-answer tests for the selection-regime experiment.

This is now the paper's downstream-consequence result, so the estimator gets the
same treatment as the H2 one: simulate judges whose behaviour is known by
construction and require it to recover them. The specific failure being guarded
against is an apparent regime effect produced by the *pool* rather than by the
judge — the naive version of this comparison has exactly that bug, because
selecting over all failures and selecting over near-misses only changes the
random-selection baseline underneath the number being reported.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def sr():
    spec = importlib.util.spec_from_file_location(
        "sel", ROOT / "scripts" / "analyze" / "selection_regime.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


NEAR = [1.0, 1.15, 1.35]
GROSS = [2.5, 4.0]


def pool(n_inst=40):
    rows = []
    for i in range(n_inst):
        rows.append({"task_id": 0, "demo": f"d{i}", "condition": "S",
                     "boundary_multiple": 0.0, "success": True})
        for m in NEAR + GROSS:
            rows.append({"task_id": 0, "demo": f"d{i}", "condition": "F",
                         "boundary_multiple": m, "success": False})
    return rows


def judge(rows, near_skill, gross_skill, noise=0.0, seed=0):
    """Scores successes at 1.0 and failures at 1 - skill for their band."""
    rng = np.random.default_rng(seed)
    out = []
    for r in rows:
        if r["success"]:
            base = 1.0
        else:
            base = 1.0 - (near_skill if r["boundary_multiple"] <= 1.35 else gross_skill)
        out.append({**r, "score": float(base + rng.normal(0, noise))})
    return out


class TestPoolConstruction:
    def test_both_bands_have_the_same_structure(self):
        m = sr()
        rows = pool()
        easy = m.instance_pools(rows, m.GROSS_MIN_MULT, 99.0)
        hard = m.instance_pools(rows, 1.0, m.NEAR_MAX_MULT)
        assert set(easy) == set(hard)
        for k in easy:
            assert easy[k][0]["success"] and hard[k][0]["success"]
            assert all(not d["success"] for d in easy[k][1] + hard[k][1])

    def test_bands_share_no_trajectories(self):
        """If a trajectory could land in both pools the comparison would be
        partly a comparison of a set with itself."""
        m = sr()
        rows = pool()
        e = {r["boundary_multiple"] for _, ds in
             m.instance_pools(rows, m.GROSS_MIN_MULT, 99.0).values() for r in ds}
        h = {r["boundary_multiple"] for _, ds in
             m.instance_pools(rows, 1.0, m.NEAR_MAX_MULT).values() for r in ds}
        assert e and h and not (e & h)

    def test_instances_without_enough_distractors_are_dropped(self):
        m = sr()
        rows = [r for r in pool(5) if not (r["demo"] == "d0" and r["boundary_multiple"] == 4.0)]
        easy = m.instance_pools(rows, m.GROSS_MIN_MULT, 99.0, n_distract=2)
        assert ("d0" not in {k[1] for k in easy})


class TestSelectionAccuracy:
    def test_perfect_judge_always_picks_the_success(self):
        m = sr()
        rows = judge(pool(), 1.0, 1.0)
        assert m.selection_accuracy(m.instance_pools(rows, 1.0, m.NEAR_MAX_MULT)) == 1.0

    def test_blind_judge_scores_the_random_baseline(self):
        """The load-bearing property: with 1 success and 2 failures a judge with
        no signal must land at exactly 1/3 in BOTH pools, so any measured
        difference between regimes cannot come from the pool."""
        m = sr()
        rows = [{**r, "score": 0.5} for r in pool()]
        for lo, hi in ((1.0, m.NEAR_MAX_MULT), (m.GROSS_MIN_MULT, 99.0)):
            assert m.selection_accuracy(m.instance_pools(rows, lo, hi)) == pytest.approx(1 / 3)

    def test_ties_share_the_win_rather_than_going_to_pool_order(self):
        """A constant-score judge must score 1/3, not 1 or 0. The exact
        estimator splits a tie k ways instead of breaking it randomly, so this
        is now an equality rather than a Monte Carlo interval."""
        m = sr()
        rows = [{**r, "score": 0.5} for r in pool()]
        pools = m.instance_pools(rows, 1.0, m.NEAR_MAX_MULT)
        s, d = next(iter(pools.values()))
        assert m.instance_win_prob(s, d) == pytest.approx(1 / 3)

    def test_partial_tie_is_scored_between_win_and_loss(self):
        """The success ties the better of two distractors: it should take half
        the win, not all of it."""
        m = sr()
        s = {"score": 1.0, "success": True}
        d = [{"score": 1.0, "success": False}, {"score": 0.0, "success": False}]
        assert m.instance_win_prob(s, d) == pytest.approx(0.5)

    def test_is_deterministic(self):
        """No simulation noise left: the difference of two of these numbers is
        the paper's headline, and Monte Carlo error in each would land in it."""
        m = sr()
        rows = judge(pool(), 0.4, 0.8, noise=0.3)
        pools = m.instance_pools(rows, 1.0, m.NEAR_MAX_MULT)
        assert m.selection_accuracy(pools) == m.selection_accuracy(pools)

    def test_inverted_judge_falls_below_chance(self):
        m = sr()
        rows = judge(pool(), -1.0, -1.0)  # failures score above successes
        assert m.selection_accuracy(m.instance_pools(rows, 1.0, m.NEAR_MAX_MULT)) < 0.1


class TestPairedDrop:
    def test_recovers_a_planted_regime_gap(self):
        m = sr()
        res = m.paired_drop(judge(pool(), near_skill=0.2, gross_skill=0.9, noise=0.15),
                            n_boot=300)
        assert res["easy_acc"] > res["hard_acc"]
        assert res["drop"] < -0.1
        assert res["drop_ci"][1] < 0, "a planted gap must have a CI excluding zero"

    def test_reports_no_gap_when_there_is_none(self):
        """The critical negative control. A judge equally good in both regimes
        must show no drop — otherwise the estimator is manufacturing the paper's
        headline out of pool structure.

        The judge is deliberately *fallible* (skill 0.35 against noise 0.4, so it
        errs in both pools). An equally-skilled but near-perfect judge picks
        correctly every time in both regimes, giving a drop of exactly zero and a
        CI of [0, 0] — which passes any "no gap" assertion while demonstrating
        nothing, because there was no variance for the estimator to get wrong.
        """
        m = sr()
        res = m.paired_drop(judge(pool(), near_skill=0.35, gross_skill=0.35, noise=0.4),
                            n_boot=300)
        assert 1 / 3 < res["easy_acc"] < 0.98, "control must be fallible, not perfect"
        lo, hi = res["drop_ci"]
        assert lo < hi, f"degenerate CI {res['drop_ci']} — the control has no variance"
        # The property that matters is that the estimator does not *declare* an
        # effect, not that the point estimate is tiny. At 40 instances a null
        # judge scatters by roughly +/-0.10, which is precisely why the CI is the
        # reported quantity and the point estimate is not.
        assert lo <= 0 <= hi, f"CI should contain zero, got {res['drop_ci']}"

    def test_null_drop_shrinks_with_more_instances(self):
        """Confirms the scatter above is sampling noise and not a structural
        asymmetry between the two bands — the near band offers three distractors
        and the gross band two, which is the obvious candidate for a built-in
        bias in the direction the paper's headline points."""
        m = sr()
        drops = [abs(m.paired_drop(judge(pool(n), 0.35, 0.35, noise=0.4), n_boot=30)["drop"])
                 for n in (100, 1200)]
        assert drops[1] < drops[0] / 2, f"null drop not shrinking with n: {drops}"

    def test_baseline_is_identical_across_regimes_by_construction(self):
        m = sr()
        res = m.paired_drop(judge(pool(), 0.3, 0.9, noise=0.2), n_boot=100)
        assert res["random_baseline"] == pytest.approx(1 / (1 + m.N_DISTRACT))

    def test_gain_retained_is_relative_to_random_not_to_zero(self):
        """Reporting hard/easy accuracy directly would understate the effect: a
        judge going 0.90 -> 0.60 has lost half its advantage over random, not a
        third of its accuracy."""
        m = sr()
        res = m.paired_drop(judge(pool(), 0.35, 0.95, noise=0.1), n_boot=100)
        manual = (res["hard_acc"] - 1 / 3) / (res["easy_acc"] - 1 / 3)
        assert res["gain_retained"] == pytest.approx(manual, rel=1e-6)
        assert res["gain_retained"] < 1.0

    def test_too_few_instances_returns_no_estimate(self):
        m = sr()
        assert "easy_acc" not in m.paired_drop(judge(pool(4), 0.3, 0.9))

    def test_is_paired_over_shared_instances(self):
        """Both pools must be evaluated on the same instances, or a difference
        in which scenes each band covers would leak into the drop."""
        m = sr()
        rows = judge(pool(30), 0.3, 0.9, noise=0.1)
        rows = [r for r in rows if not (r["demo"] == "d0" and r["boundary_multiple"] == 2.5)]
        res = m.paired_drop(rows, n_boot=50)
        assert res["n_inst"] == 29
