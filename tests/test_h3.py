"""Known-answer tests for the H3 pipeline (§4.5).

Built the same way as the H2 tests: simulate reward models whose behaviour is
known by construction, and require the estimators to recover it. The failure
mode being guarded against is a pipeline that produces a plausible correlation
regardless of what is true.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nearmiss import metrics  # noqa: E402

MULTS = [0.25, 0.5, 0.75, 1.0, 1.15, 1.35, 1.7, 2.5, 4.0]


def h3():
    spec = importlib.util.spec_from_file_location("h3x", ROOT / "scripts" / "analyze" / "h3_experiment.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pool(n_inst=30, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_inst):
        b = rng.uniform(2.5, 3.5)
        out.append({"task_id": 0, "demo": f"d{i}", "condition": "S",
                    "boundary_multiple": 0.0, "target_offset_m": 0.005, "success": True})
        for m in MULTS:
            out.append({"task_id": 0, "demo": f"d{i}",
                        "condition": "P_ok" if m < 1 else "F", "boundary_multiple": m,
                        "target_offset_m": b * m * (1 + rng.normal(0, 0.18)) / 100,
                        "success": m < 1})
    return out


def scored(rows, near_skill, gross_skill, seed=0, noise=0.35):
    rng = np.random.default_rng(seed)
    out = []
    for r in rows:
        if r["success"]:
            base = 1.0
        else:
            skill = near_skill if r["boundary_multiple"] <= 1.35 else gross_skill
            base = 1.0 - skill
        out.append({**r, "score": float(base + rng.normal(0, noise))})
    return out


class TestBestOfN:
    def test_perfect_scorer_gains(self):
        m = h3()
        rows = [{**r, "score": 1.0 if r["success"] else 0.0} for r in pool()]
        assert m.best_of_n_gain(rows) > 0.2

    def test_random_scorer_gains_nothing_in_expectation(self):
        """One signal-free scorer is NOT zero-gain: it imposes an arbitrary but
        fixed ranking that may happen to favour successes or failures. Only the
        expectation over such rankings is zero, and the spread around it is the
        noise floor an observed gain must clear."""
        m = h3()
        rows = pool()
        rng = np.random.default_rng(0)
        gains = [m.best_of_n_gain([{**r, "score": float(rng.random())} for r in rows],
                                  seed=int(rng.integers(1 << 30))) for _ in range(40)]
        assert abs(np.mean(gains)) < 0.03, "expectation over random scorers must be ~0"
        assert np.std(gains) > 0.01, "and the spread is real, not zero"

    def test_reports_a_noise_floor(self):
        m = h3()
        sd, p95 = m.bon_null(pool(), n_sim=60)
        assert sd > 0 and p95 > sd

    def test_constant_scorer_gains_nothing(self):
        """Ties must break randomly. A degenerate rung that returns the same
        score for everything would otherwise pick by pool order and could look
        spuriously good or bad."""
        m = h3()
        rows = [{**r, "score": 0.5} for r in pool()]
        assert abs(m.best_of_n_gain(rows)) < 0.05

    def test_inverted_scorer_loses(self):
        m = h3()
        rows = [{**r, "score": 0.0 if r["success"] else 1.0} for r in pool()]
        assert m.best_of_n_gain(rows) < -0.2

    def test_is_deterministic_given_a_seed(self):
        m = h3()
        rows = scored(pool(), 0.5, 0.7)
        assert m.best_of_n_gain(rows, seed=3) == m.best_of_n_gain(rows, seed=3)


class TestRungMetrics:
    def test_near_and_gross_use_disjoint_trajectories(self):
        """The gross competitor must share no trajectories with the near band,
        or the two metrics are correlated by construction."""
        m = h3()
        rows = scored(pool(), 0.5, 0.7)
        near = {r["boundary_multiple"] for r in rows
                if r["condition"] == "F" and r["boundary_multiple"] <= m.NEAR_MAX_MULT}
        gross = {r["boundary_multiple"] for r in rows
                 if r["condition"] == "F" and r["boundary_multiple"] >= 2.5}
        assert near and gross and not (near & gross)

    def test_recovers_planted_skill_ordering(self):
        m = h3()
        weak = m.rung_metrics(scored(pool(), 0.1, 0.7, seed=1))
        strong = m.rung_metrics(scored(pool(), 0.9, 0.7, seed=1))
        assert strong["near_auroc"] > weak["near_auroc"] + 0.15
        assert abs(strong["gross_auroc"] - weak["gross_auroc"]) < 0.15

    def test_flags_a_constant_rung(self):
        m = h3()
        rows = [{**r, "score": 0.5} for r in pool()]
        assert m.rung_metrics(rows)["score_sd"] < 1e-9


class TestDissociation:
    def _ladder(self, near_fn, gross_fn, n=16):
        m = h3()
        return [m.rung_metrics(scored(pool(), near_fn(i), gross_fn(i), seed=i)) for i in range(n)]

    def test_near_only_ladder_dissociates_against_gross(self):
        """The signature H3 is looking for: gain tracks near-miss skill while
        gross-failure skill is flat."""
        ms = self._ladder(lambda i: 0.1 + 0.055 * i, lambda i: 0.7)
        g = np.array([x["bon_gain"] for x in ms])
        n = np.array([x["near_auroc"] for x in ms])
        gr = np.array([x["gross_auroc"] for x in ms])
        assert metrics.spearman(g, n) > 0.5
        assert abs(metrics.spearman(g, gr)) < 0.5

    def test_gross_only_ladder_does_not(self):
        """Negative control: if only gross skill varies, near-miss skill must
        not appear to predict gain."""
        ms = self._ladder(lambda i: 0.5, lambda i: 0.1 + 0.055 * i)
        g = np.array([x["bon_gain"] for x in ms])
        n = np.array([x["near_auroc"] for x in ms])
        assert metrics.spearman(g, n) < 0.5

    def test_overall_accuracy_is_contaminated_by_the_near_band(self):
        """Documents a real limitation: 'overall' accuracy is computed over a
        pool that contains the near-miss failures, so it correlates with
        near_auroc by construction. That is why the gross-only contrast is
        reported alongside the preregistered one."""
        ms = self._ladder(lambda i: 0.1 + 0.055 * i, lambda i: 0.7)
        g = np.array([x["bon_gain"] for x in ms])
        o = np.array([x["overall_acc"] for x in ms])
        gr = np.array([x["gross_auroc"] for x in ms])
        assert metrics.spearman(g, o) > metrics.spearman(g, gr)
