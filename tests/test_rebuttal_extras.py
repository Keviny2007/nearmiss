"""Known-answer tests for scripts/analyze/rebuttal_extras.py, and a check of the committed output."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rebuttal_extras", ROOT / "scripts/analyze/rebuttal_extras.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)


def test_agreement_counts_only_rollouts_scored_twice():
    first = {("s", "a"): 1.0, ("s", "b"): 0.0, ("s", "c"): 3.0, ("s", "d"): float("nan"), ("s", "e"): 1.0}
    second = {("s", "a"): 1.0, ("s", "b"): 1.0, ("s", "c"): 5.0, ("s", "d"): 1.0, ("s", "z"): 1.0}
    got = ex.agreement(first, second)
    assert got == {"n": 3, "same": 1, "within_one": 2}


def _cell(passes, lo, retained):
    return {"passes_screen": passes, "gap": [0.1, lo, 0.2], "selection": {"gain_retained": retained}}


def test_api_families_counts_cells():
    judges = ex.GPT_CLAUDE + ex.GEMINI
    summary = {f"libero_{s}": {"judges": {j: _cell(True, 0.05, 0.4) for j in judges}} for s in ex.SUITES}
    bounds = {f"libero_{s}": {j: {"control_effect": [0.01, -0.01, 0.03]} for j in judges} for s in ex.SUITES}
    # one cell fails the screen, one has an interval that reaches zero, one keeps less, one penalises
    summary["libero_goal"]["judges"]["gemini_zs"] = _cell(False, 0.05, 0.4)
    summary["libero_goal"]["judges"]["gpt55_zs"] = _cell(True, -0.01, 0.1)
    bounds["libero_spatial"]["claude_binary"]["control_effect"] = [0.03, 0.01, 0.05]
    got = ex.api_families(summary, bounds)
    assert got["all"]["cells"] == 18 and got["gpt_claude"]["cells"] == 12 and got["gemini"]["cells"] == 6
    assert got["all"]["pass_screen"] == 17 and got["gemini"]["pass_screen"] == 5
    assert got["all"]["gap_interval_above_zero"] == 17
    assert got["all"]["erased_max"] == pytest.approx(0.9) and got["all"]["erased_min"] == pytest.approx(0.6)
    assert got["all"]["penalty_significant"] == 1 and got["gemini"]["penalty_significant"] == 0


def test_views_average_leaves_out_encoders_and_unmatched_judges():
    def judge(dn, dg):
        return {"identical_rollouts": {"delta_near": dn, "delta_gap": dg}}
    x = {"functional_on_both": ["7b_binary", "q3vl8_binary", "dinov2_crop50", "claude_zs"],
         "judges": {"7b_binary": judge(0.02, -0.04), "q3vl8_binary": judge(0.06, -0.08),
                    "dinov2_crop50": judge(0.9, 0.9), "claude_zs": {}}}
    got = ex.views({"cam512": {"libero_object": x}, "wrist": {"libero_object": x}})
    assert got["wrist"]["libero_object"]["n_judges"] == 2
    assert got["wrist"]["libero_object"]["delta_near"] == pytest.approx(0.04)
    assert got["cam512"]["libero_object"]["delta_gap"] == pytest.approx(-0.06)


def test_committed_output_matches_the_numbers_quoted_in_the_paper():
    d = json.loads((ROOT / "results/rebuttal_extras.json").read_text())
    v = d["variance"]
    assert (round(v["core_gpt_claude"]["task"], 2), round(v["core_gpt_claude"]["judge"], 2)) == (0.40, 0.05)
    assert (round(v["api_only"]["task"], 2), round(v["api_only"]["judge"], 2)) == (0.72, 0.05)
    a = d["api_families"]["all"]
    assert (a["cells"], a["pass_screen"], a["gap_interval_above_zero"], a["penalty_significant"]) == (18, 18, 18, 1)
    assert (round(100 * a["erased_min"]), round(100 * a["erased_max"])) == (36, 93)
    assert d["repeat_calls"]["binary"] == {"n": 50, "same": 49, "within_one": 50}
    dist = d["distance"]
    assert [round(dist[s]["near_failure_median_cm"], 1) for s in ex.SUITES] == [3.7, 10.9, 4.1]
    assert round(100 * dist["spatial"]["rule_3cm_decides_min"], 1) == 98.6
    assert (round(dist["object"]["success_p95_cm"], 1), round(dist["object"]["failure_p05_cm"], 1)) == (4.1, 6.9)
    w = d["views"]["wrist"]
    assert [round(w[f"libero_{s}"]["delta_gap"], 2) for s in ex.SUITES] == [-0.01, -0.09, -0.05]
