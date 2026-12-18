"""Known-answer tests for the paired judge-vs-judge selection estimator.

The estimator exists to decide whether a frozen encoder really beats a VLM
judge, and its first real answer was "the +0.202 headline has a CI covering
zero". An estimator that delivers that verdict has to be shown to detect a real
effect when one exists, or it is just a machine for producing null results.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "analyze" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def mods():
    return _load("encoder_vs_vlm"), _load("selection_regime")


def synth(n_inst=31, offset=0.0, seed=0, n_distract=3):
    """One success and `n_distract` near-band failures per instance.

    `offset` shifts only the success scores, so it plants a judge that is
    genuinely better at picking the success out of its own pool.
    """
    r = np.random.default_rng(seed)
    rows = []
    for i in range(n_inst):
        rows.append({"task_id": i % 6, "demo": i, "condition": "S",
                     "score": float(r.normal(0.6, 0.15) + offset),
                     "boundary_multiple": 0.0})
        for _ in range(n_distract):
            rows.append({"task_id": i % 6, "demo": i, "condition": "F",
                         "score": float(r.normal(0.5, 0.15)),
                         "boundary_multiple": 1.2})
    return rows


class TestNull:
    def test_self_comparison_is_exactly_zero(self, mods):
        ev, sr = mods
        rows = synth()
        res = ev.paired_judge_diff(rows, rows, sr)
        assert res["diff"] == pytest.approx(0.0, abs=1e-12)
        assert res["ci"] == pytest.approx([0.0, 0.0], abs=1e-12)

    def test_equal_skill_interval_covers_zero(self, mods):
        ev, sr = mods
        res = ev.paired_judge_diff(synth(seed=1), synth(seed=2), sr)
        assert res["ci"][0] <= 0 <= res["ci"][1]

    def test_equal_skill_is_not_systematically_signed(self, mods):
        """The point estimate wanders; it must not lean one way across seeds.

        This is the check that would have caught a pairing bug: if the two arms
        were misaligned, the difference would still average out only if the
        misalignment were symmetric, and it usually is not.
        """
        ev, sr = mods
        diffs = [ev.paired_judge_diff(synth(seed=100 + i), synth(seed=500 + i),
                                      sr, n_boot=400)["diff"] for i in range(12)]
        assert abs(float(np.mean(diffs))) < 0.08


class TestPlantedEffect:
    def test_recovers_a_large_planted_advantage(self, mods):
        ev, sr = mods
        res = ev.paired_judge_diff(synth(offset=0.35, seed=3), synth(seed=4), sr)
        assert res["diff"] > 0
        assert res["ci"][0] > 0

    def test_sign_follows_the_planted_direction(self, mods):
        ev, sr = mods
        worse = ev.paired_judge_diff(synth(seed=4), synth(offset=0.35, seed=3), sr)
        assert worse["diff"] < 0
        assert worse["ci"][1] < 0

    def test_is_underpowered_for_small_effects_at_this_n(self, mods):
        """Documents the limitation rather than hiding it.

        The real libero_10 comparison has n=28 and a point estimate of +0.202
        whose interval covers zero. That is only interpretable if we know the
        estimator cannot resolve modest effects at this sample size -- otherwise
        a null would read as evidence of no difference.
        """
        ev, sr = mods
        hits = sum(ev.paired_judge_diff(synth(offset=0.05, seed=1000 + t),
                                        synth(seed=5000 + t), sr,
                                        n_boot=400, seed=t)["ci"][0] > 0
                   for t in range(40))
        assert hits < 20, "a small effect should NOT be reliably detected at n=31"


class TestPairing:
    def test_only_shared_instances_are_compared(self, mods):
        ev, sr = mods
        a = synth(n_inst=31, seed=7)
        b = [r for r in synth(n_inst=31, seed=7) if r["demo"] < 20]
        res = ev.paired_judge_diff(a, b, sr)
        assert res["n_inst"] == 20

    def test_too_few_instances_returns_no_estimate(self, mods):
        ev, sr = mods
        res = ev.paired_judge_diff(synth(n_inst=5), synth(n_inst=5, seed=1), sr)
        assert "diff" not in res


class TestHolm:
    def test_single_pvalue_is_unchanged(self, mods):
        ev, _ = mods
        assert ev.holm(np.array([0.03]))[0] == pytest.approx(0.03)

    def test_order_is_preserved_and_monotone(self, mods):
        ev, _ = mods
        adj = ev.holm(np.array([0.01, 0.5, 0.04]))
        assert adj[0] <= adj[2] <= adj[1]
        assert all(0 <= a <= 1 for a in adj)
