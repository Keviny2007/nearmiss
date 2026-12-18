"""Known-answer tests for the task-vs-judge variance decomposition.

This estimator now carries a claim that reframes the paper — that near-miss
discrimination is mostly a property of the task — so it gets the same treatment
as the others: plant a grid whose answer is known and require it to be recovered,
including the cases where the answer is "the opposite of what we hope".
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def tv():
    spec = importlib.util.spec_from_file_location(
        "tv", ROOT / "scripts" / "analyze" / "task_variance.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def grid(task_effects, judge_effects, base=0.7, noise=0.0, seed=0):
    """cells keyed (suite, task, judge) with planted additive effects."""
    rng = np.random.default_rng(seed)
    return {("s", t, f"j{j}"): base + te + je + rng.normal(0, noise)
            for t, te in enumerate(task_effects)
            for j, je in enumerate(judge_effects)}


JUDGES = [f"j{i}" for i in range(4)]


class TestDecomposition:
    def test_task_dominated_grid(self):
        m = tv()
        r = m.decompose(grid([-0.2, -0.1, 0.0, 0.1, 0.2], [0.0] * 4), JUDGES)
        assert r["var_task"] > 0.95 and r["var_judge"] < 0.05
        assert r["task_to_judge_ratio"] > 20

    def test_judge_dominated_grid(self):
        """The negative control. If the estimator reports task dominance here it
        is manufacturing the paper's conclusion."""
        m = tv()
        r = m.decompose(grid([0.0] * 5, [-0.2, -0.1, 0.1, 0.2]), JUDGES)
        assert r["var_judge"] > 0.95 and r["var_task"] < 0.05
        assert r["task_to_judge_ratio"] < 0.05

    def test_balanced_grid_splits_evenly(self):
        m = tv()
        r = m.decompose(grid([-0.15, 0.0, 0.15], [-0.15, -0.05, 0.05, 0.15]), JUDGES)
        assert 0.3 < r["var_task"] < 0.7 and 0.3 < r["var_judge"] < 0.7

    def test_components_do_not_exceed_total(self):
        m = tv()
        r = m.decompose(grid([-0.2, 0.1, 0.2], [-0.1, 0.0, 0.05, 0.1], noise=0.05), JUDGES)
        assert r["var_task"] + r["var_judge"] + r["var_residual"] == pytest.approx(1.0)
        assert r["var_residual"] >= -1e-9

    def test_incomplete_cells_are_dropped_not_imputed(self):
        """An unbalanced grid confounds the two effects with which judges were
        run on which tasks — exactly what the decomposition exists to separate."""
        m = tv()
        cells = grid([-0.2, -0.1, 0.0, 0.1], [0.0] * 4)
        del cells[("s", 1, "j2")]
        r = m.decompose(cells, JUDGES)
        assert r["n_tasks"] == 3 and ("s", 1) in r["dropped_tasks"]

    def test_refuses_a_grid_too_small_to_decompose(self):
        m = tv()
        with pytest.raises(SystemExit):
            m.decompose(grid([0.0, 0.1], [0.0] * 4), JUDGES)


class TestNearAuroc:
    def _rows(self, n_inst=12, skill=1.0):
        rows = []
        for i in range(n_inst):
            rows.append({"task_id": 0, "demo": f"d{i}", "condition": "S",
                         "boundary_multiple": 0.0, "score": 1.0})
            for mult in (1.0, 1.35, 4.0):
                rows.append({"task_id": 0, "demo": f"d{i}", "condition": "F",
                             "boundary_multiple": mult, "score": 1.0 - skill})
        return rows

    def test_perfect_judge(self):
        assert tv().near_auroc(self._rows()) == 1.0

    def test_uses_only_the_near_band(self):
        """Gross failures must not leak in, or the metric is the aggregate one
        the paper is arguing against."""
        m = tv()
        rows = self._rows(skill=0.0)
        for r in rows:
            if r["condition"] == "F" and r["boundary_multiple"] >= 2.5:
                r["score"] = -99.0  # trivially separable, must be excluded
        assert m.near_auroc(rows) == pytest.approx(0.5)

    def test_returns_none_when_the_cell_is_too_thin(self):
        m = tv()
        assert m.near_auroc(self._rows(n_inst=2)) is None

    def test_needs_a_matching_success(self):
        """A near-miss whose instance has no verified success cannot be scored
        against anything."""
        m = tv()
        rows = [r for r in self._rows() if r["condition"] != "S"]
        assert m.near_auroc(rows) is None
