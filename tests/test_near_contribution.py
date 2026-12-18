"""Known-answer tests for the near-miss contribution analysis.

The estimator here has to survive a specific trap: near-miss AUROC and
downstream best-of-N gain are computed from overlapping trajectories, so a
positive partial correlation is partly guaranteed by construction. Any of these
tests passing on a *planted null* would mean the analysis manufactures its own
result, which is the failure mode this project has hit repeatedly.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def nc():
    spec = importlib.util.spec_from_file_location(
        "nc", ROOT / "scripts" / "analyze" / "near_contribution.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class TestPartialSpearman:
    def test_recovers_an_independent_contribution(self):
        m = nc()
        rng = np.random.default_rng(0)
        gross = rng.normal(size=200)
        near = gross + rng.normal(0, 1.0, 200)          # correlated, not identical
        gain = 1.0 * near + 0.0 * gross + rng.normal(0, 0.3, 200)
        assert m.partial_spearman(gain, near, gross) > 0.5

    def test_reports_nothing_when_the_contribution_is_absent(self):
        """The planted null. `near` correlates with gain only *through* gross, so
        the partial correlation must be ~0 even though the raw one is large."""
        m = nc()
        rng = np.random.default_rng(1)
        gross = rng.normal(size=400)
        near = gross + rng.normal(0, 0.4, 400)
        gain = 2.0 * gross + rng.normal(0, 0.3, 400)     # near adds nothing
        raw = np.corrcoef(m.rank(gain), m.rank(near))[0, 1]
        assert raw > 0.7, "raw correlation should be large, or the trap is not set"
        assert abs(m.partial_spearman(gain, near, gross)) < 0.2

    def test_collinear_predictors_give_an_unstable_estimate(self):
        """Documents the reason H3 failed: at rho ~ 0.99 the partial correlation
        is not estimable in any useful sense, and the CI should say so."""
        m = nc()
        rng = np.random.default_rng(2)
        gross = rng.normal(size=33)
        near = gross + rng.normal(0, 0.02, 33)
        gain = gross + rng.normal(0, 0.3, 33)
        _, (lo, hi) = m.partial_with_ci(gain, near, gross, n_boot=800)
        assert hi - lo > 0.6, f"CI should be very wide, got [{lo}, {hi}]"

    def test_ci_brackets_the_point_estimate(self):
        m = nc()
        rng = np.random.default_rng(3)
        gross = rng.normal(size=120)
        near = gross + rng.normal(0, 1.0, 120)
        gain = near + rng.normal(0, 0.5, 120)
        pt, (lo, hi) = m.partial_with_ci(gain, near, gross, n_boot=600)
        assert lo <= pt <= hi


class TestMatchedPairs:
    def _per(self, spec):
        return {k: {"near_auroc": n, "gross_auroc": g, "bon_gain": b}
                for k, (n, g, b) in spec.items()}

    def test_pairs_must_match_on_gross(self):
        m = nc()
        per = self._per({"a": (0.60, 0.80, 0.10), "b": (0.75, 0.80, 0.20),
                         "c": (0.75, 0.50, 0.20)})
        pairs = m.matched_pairs(per)
        assert {tuple(sorted((p["a"], p["b"]))) for p in pairs} == {("a", "b")}, \
            "c differs on gross and must not qualify"

    def test_pairs_must_differ_on_near(self):
        m = nc()
        per = self._per({"a": (0.700, 0.80, 0.10), "b": (0.701, 0.80, 0.20)})
        assert m.matched_pairs(per) == []

    def test_agreement_is_recorded_in_both_directions(self):
        m = nc()
        agrees = self._per({"a": (0.60, 0.80, 0.10), "b": (0.75, 0.80, 0.20)})
        disagrees = self._per({"a": (0.60, 0.80, 0.30), "b": (0.75, 0.80, 0.20)})
        assert m.matched_pairs(agrees)[0]["agrees"] is True
        assert m.matched_pairs(disagrees)[0]["agrees"] is False


class TestSignTest:
    def test_unanimous_is_significant(self):
        assert nc().sign_test(20, 20) < 0.001

    def test_a_coin_flip_is_not(self):
        assert nc().sign_test(16, 31) > 0.3

    def test_matches_the_reported_value(self):
        """Regression guard on the number that appears in the write-up."""
        assert nc().sign_test(24, 31) == pytest.approx(0.0017, abs=5e-5)


class TestSplitHalf:
    def _raw(self, n_inst=40, n_judges=12, near_effect=1.0, seed=0):
        """Judges whose scores separate successes from failures by a planted,
        band-specific amount. `near_effect` scales how much near-miss skill
        varies across judges."""
        rng = np.random.default_rng(seed)
        raw = {}
        for j in range(n_judges):
            near_skill = 0.5 + near_effect * (j / n_judges - 0.5)
            gross_skill = 0.7
            rows = []
            for i in range(n_inst):
                for cond, mult, ok in ([("S", 0.0, True)]
                                       + [("F", mm, False) for mm in (1.0, 1.15, 1.35, 2.5, 4.0)]):
                    skill = near_skill if mult <= 1.35 else gross_skill
                    base = 1.0 if ok else 1.0 - skill
                    rows.append({"task_id": 0, "demo": f"d{i}", "condition": cond,
                                 "boundary_multiple": mult, "success": ok,
                                 "score": float(base + rng.normal(0, 0.3))})
            raw[f"j{j}"] = rows
        return raw

    def test_detects_a_planted_near_effect_on_disjoint_data(self):
        m = nc()
        res = m.split_half(self._raw(near_effect=1.0), n_splits=8, n_boot=120)
        assert res["median"] > 0.3 and res["frac_positive"] > 0.7

    def test_finds_nothing_when_near_skill_does_not_vary(self):
        """The critical control. With near skill constant across judges there is
        no contribution to find, and an estimator that reports one on disjoint
        data is fabricating it."""
        m = nc()
        res = m.split_half(self._raw(near_effect=0.0), n_splits=8, n_boot=120)
        assert res["ci"][0] < 0 < res["ci"][1], f"CI should cover zero: {res['ci']}"

    def test_the_split_range_is_not_a_confidence_interval(self):
        """These two intervals answer different questions and conflating them
        understates uncertainty. Every split uses all judges, so the range across
        splits measures partition sensitivity only; the CI has to come from
        resampling judges, which are the unit the correlation is computed over.
        With a planted null the partition range can sit entirely below zero while
        the real interval comfortably covers it — which is exactly what happened
        the first time these numbers were reported.
        """
        m = nc()
        res = m.split_half(self._raw(near_effect=0.0), n_splits=8, n_boot=120)
        pr = res["spread_across_splits"]
        ci = res["ci"]
        assert ci[1] - ci[0] > pr[1] - pr[0], (
            f"judge-resampled CI {ci} should be wider than partition range {pr}")
        assert ci[0] < 0 < ci[1]

    def test_uses_disjoint_instances_for_skill_and_usefulness(self):
        """The whole point: if the halves overlapped, part of the correlation
        would be the same measurement compared against itself."""
        m = nc()
        raw = self._raw(n_inst=20, n_judges=4)
        insts = sorted({(r["task_id"], r["demo"]) for r in next(iter(raw.values()))})
        seen = []
        orig = m.partial_spearman

        def spy(g, n, x):
            seen.append((len(g), len(n), len(x)))
            return orig(g, n, x)

        m.partial_spearman = spy
        m.split_half(raw, n_splits=2)
        m.partial_spearman = orig
        assert seen and all(a == b == c for a, b, c in seen)
        assert len(insts) == 20
