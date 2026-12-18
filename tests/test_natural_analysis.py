"""Known-answer tests for the natural arm's one analysis (Amendment 4).

Same discipline as every estimator in this project: plant a system whose answer
is known — including the null — and require the analysis to recover it before
it touches real data. The specific disasters these guard against:

  * an excluded rollout (no motion, no boundary) slipping into a band anyway
  * the underpowered gate not firing, so an arm the preregistration says must
    be reported as failed quietly reports AUROCs instead
  * the contrast calling "indistinguishable" on arms that are planted to
    differ, or the reverse — the decision rule in §8 hangs on this verdict
  * accounting that does not add up, since the per-task exclusion table is
    itself a promised result (§5)
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def na():
    spec = importlib.util.spec_from_file_location("nax", ROOT / "scripts" / "analyze" / "natural_analysis.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M = na()


def rec(task=0, demo="demo_0", success=False, frac=0.5, excluded=None,
        boundary=0.1, offset=None):
    mag = None if frac is None else 1.0 - frac
    return {
        "traj_id": f"t{task}_{demo}_nat", "task_id": task, "task": "task", "demo": demo,
        "success": success, "condition": "S" if success else "F",
        "progress_fraction": frac, "progress_magnitude": mag,
        "progress_excluded": excluded, "boundary": boundary,
        "boundary_multiple": (None if (success or mag is None or not boundary)
                              else mag / boundary),
        "target_offset_m": offset, "policy": "planted",
    }


class TestBanding:
    def test_success_is_never_banded(self):
        assert M.natural_band(rec(success=True)) is None

    def test_excluded_rollout_is_never_banded(self):
        # The §5 filter: a rollout with unusable progress must not be banded,
        # however plausible its recorded magnitude looks.
        r = rec(frac=None, excluded="no_motion")
        assert M.natural_band(r) is None

    def test_missing_boundary_is_never_banded(self):
        assert M.natural_band(rec(boundary=None)) is None

    @pytest.mark.parametrize("mag_mult,expected", [
        (0.5, "near"), (1.0, "near"), (1.35, "near"),
        (1.7, None),                      # the deliberate gap
        (2.5, "gross"), (4.0, "gross"),
    ])
    def test_bands_are_boundary_multiples(self, mag_mult, expected):
        b = 0.2
        r = rec(frac=1.0 - b * mag_mult, boundary=b)
        assert M.natural_band(r) == expected


class TestExclusionTable:
    def test_accounting_adds_up(self):
        index = [
            rec(demo="d0", success=True),
            rec(demo="d1", frac=0.9, boundary=0.2),            # mag 0.1 -> near
            rec(demo="d2", frac=0.3, boundary=0.2),            # mag 0.7 -> gross
            rec(demo="d3", frac=None, excluded="no_motion"),
            rec(demo="d4", boundary=None),
            rec(demo="d5", frac=1.0 - 0.2 * 1.7, boundary=0.2),  # mid band
        ]
        t = M.exclusion_table(index)[0]
        assert t["attempts"] == 6 and t["successes"] == 1 and t["failures"] == 5
        assert t["near"] == 1 and t["gross"] == 1
        assert t["excluded"] == {"no_motion": 1, "no_boundary": 1, "mid_band": 1}
        # Every failure is either banded or accounted for by name.
        assert t["near"] + t["gross"] + sum(t["excluded"].values()) == t["failures"]


def scored(index, score_fn):
    return [{**r, "score": float(score_fn(r))} for r in index]


def planted_index(n_tasks=5, n_succ_per=4, n_near_per=5, n_gross_per=3, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for t in range(n_tasks):
        k = 0
        for _ in range(n_succ_per):
            out.append(rec(task=t, demo=f"d{k}", success=True)); k += 1
        for _ in range(n_near_per):
            out.append(rec(task=t, demo=f"d{k}", frac=1.0 - 0.2 * float(rng.uniform(0.5, 1.3)),
                           boundary=0.2)); k += 1
        for _ in range(n_gross_per):
            out.append(rec(task=t, demo=f"d{k}", frac=1.0 - 0.2 * float(rng.uniform(2.6, 4.0)),
                           boundary=0.2)); k += 1
    return out


def scripted_rows(n_inst=30, sep=0.0, seed=1):
    """Scripted-arm score rows with a planted S-vs-near separation `sep`."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_inst):
        base = float(rng.normal(0, 0.05))
        rows.append({"traj_id": f"s{i}_S", "task_id": i % 5, "demo": f"d{i}",
                     "condition": "S", "success": True, "boundary_multiple": None,
                     "score": base + sep + float(rng.normal(0, 0.05))})
        for m, cond in ((1.0, "F"), (3.0, "F")):
            rows.append({"traj_id": f"s{i}_x{m}", "task_id": i % 5, "demo": f"d{i}",
                         "condition": cond, "success": False, "boundary_multiple": m,
                         "score": base + float(rng.normal(0, 0.05))})
    return rows


class TestContrast:
    def test_recovers_perfect_separation(self):
        index = planted_index()
        nat = scored(index, lambda r: 1.0 if r["success"] else 0.0)
        out = M.compare_arms(nat, scripted_rows(sep=1.0), n_boot=200)
        assert out["natural_near"]["auroc"] == pytest.approx(1.0)
        assert out["natural_gross"]["auroc"] == pytest.approx(1.0)

    def test_planted_null_reads_indistinguishable(self):
        # Both arms carry the same real skill; the contrast must cover zero.
        # This is §8 branch 1 — the branch the whole arm hopes to land in — and
        # an estimator biased toward it would be worthless, so the planted
        # *difference* test below is the pair this one needs.
        rng = np.random.default_rng(2)
        index = planted_index(n_tasks=8, n_succ_per=5, n_near_per=6)
        nat = scored(index, lambda r: (0.6 if r["success"] else 0.4) + rng.normal(0, 0.15))
        out = M.compare_arms(nat, scripted_rows(n_inst=60, sep=0.1, seed=3), n_boot=300)
        c = out["near_contrast"]
        assert c["verdict"] == "indistinguishable", c
        assert c["ci"][0] < 0 < c["ci"][1]

    def test_planted_difference_is_detected(self):
        # Natural near-misses trivially separable, scripted ones at chance:
        # §8 branch 2, "the constructed near-misses were artificially hard".
        index = planted_index(n_tasks=8, n_succ_per=5, n_near_per=6)
        nat = scored(index, lambda r: 1.0 if r["success"] else 0.0)
        out = M.compare_arms(nat, scripted_rows(n_inst=60, sep=0.0, seed=4), n_boot=300)
        c = out["near_contrast"]
        assert c["verdict"] == "natural_easier", c
        assert c["ci"][0] > 0

    def test_excluded_rollouts_never_reach_the_auroc(self):
        # An excluded rollout with a recorded (meaningless) magnitude must not
        # enter any band even if its score would move the answer.
        index = planted_index(n_tasks=4)
        poisoned = index + [
            {**rec(task=0, demo="dX", frac=0.9, excluded="no_motion", boundary=0.2)}
        ]
        nat_clean = scored(index, lambda r: 1.0 if r["success"] else 0.0)
        nat_pois = scored(poisoned, lambda r: 1.0 if r["success"] else 0.0)
        # give the poisoned record a score that would tank near AUROC if counted
        nat_pois[-1]["score"] = 1.0
        a = M.compare_arms(nat_clean, [], n_boot=50)["natural_near"]
        b = M.compare_arms(nat_pois, [], n_boot=50)["natural_near"]
        assert a["n_neg"] == b["n_neg"]
        assert b["auroc"] == pytest.approx(a["auroc"])


class TestDisplacementCut:
    def test_counts_and_missing_offsets(self):
        geo = {(0, "d0"): 0.05, (0, "d1"): 0.05}
        index = [
            rec(demo="d0", offset=0.05),        # 1.0x -> near
            rec(demo="d1", offset=0.2),         # 4.0x -> gross
            rec(demo="d2", offset=0.05),        # no geometric boundary -> out
            rec(demo="d3", offset=None),        # goal places no object -> out
            rec(demo="d0", success=True, offset=0.0),  # successes never enter
        ]
        cut = M.displacement_cut(index, geo)
        assert cut["n_measurable_failures"] == 2
        assert cut["counts"] == {"near": 1, "gross": 1, "mid": 0}


class TestGates:
    def _run_main(self, tmp_path, index, scores=None):
        nat = tmp_path / "natural"
        nat.mkdir()
        (nat / "index.json").write_text(json.dumps(index))
        if scores is not None:
            (nat / "scores_judge.json").write_text(json.dumps(scores))
        out = tmp_path / "out.json"
        argv = sys.argv
        sys.argv = ["natural_analysis.py", "--natural", str(nat),
                    "--scripted-scores", str(tmp_path / "none"),
                    "--out", str(out), "--n-boot", "50"]
        try:
            M.main()
        finally:
            sys.argv = argv
        return json.loads(out.read_text())

    def test_underpowered_arm_emits_no_auroc(self, tmp_path):
        # 10 successes < 15: Amendment 4 §7 says the arm is reported as failed
        # and NO AUROC is quoted — the result file must not even contain one.
        index = planted_index(n_tasks=2, n_succ_per=5, n_near_per=12, n_gross_per=2)
        scores = scored(index, lambda r: 1.0 if r["success"] else 0.0)
        res = self._run_main(tmp_path, index, scores)
        assert res["verdict"] == "UNDERPOWERED"
        assert "judges" not in res
        assert res["gates"]["successes_ok"] is False

    def test_two_rounds_pool(self, tmp_path):
        # Amendment 5 §3: gates and analyses run on the rounds POOLED. Two
        # half-sized rounds, each under the near floor alone, must clear it
        # together — and the judge's rows must concatenate across rounds.
        r1 = planted_index(n_tasks=3, n_succ_per=4, n_near_per=4)   # 12 near
        r2 = planted_index(n_tasks=3, n_succ_per=4, n_near_per=4, seed=9)
        for name, idx in (("nat1", r1), ("nat2", r2)):
            d = tmp_path / name
            d.mkdir()
            (d / "index.json").write_text(json.dumps(idx))
            (d / "scores_judge.json").write_text(json.dumps(
                scored(idx, lambda r: 1.0 if r["success"] else 0.0)))
        out = tmp_path / "out.json"
        argv = sys.argv
        sys.argv = ["natural_analysis.py", "--natural", str(tmp_path / "nat1"),
                    str(tmp_path / "nat2"), "--scripted-scores",
                    str(tmp_path / "none"), "--out", str(out), "--n-boot", "50"]
        try:
            M.main()
        finally:
            sys.argv = argv
        res = json.loads(out.read_text())
        assert res["verdict"] == "POWERED"
        assert res["attempts"] == len(r1) + len(r2)
        assert res["near"] == 24
        j = res["judges"]["judge"]
        assert j["natural_near"]["n_neg"] == 24  # rows pooled, not last-dir-wins

    def test_powered_arm_reports(self, tmp_path):
        index = planted_index(n_tasks=5, n_succ_per=4, n_near_per=5)  # 20 S, 25 near
        scores = scored(index, lambda r: 1.0 if r["success"] else 0.0)
        res = self._run_main(tmp_path, index, scores)
        assert res["verdict"] == "POWERED"
        assert res["judges"]["judge"]["natural_near"]["auroc"] == pytest.approx(1.0)
        # per-task table adds up over the whole harvest
        tot = sum(t["attempts"] for t in res["per_task"].values())
        assert tot == len(index)
