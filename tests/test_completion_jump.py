"""The score jump at the boundary (scripts/analyze/completion_jump.py)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "analyze"))
_spec = importlib.util.spec_from_file_location("completion_jump", ROOT / "scripts/analyze/completion_jump.py")
cj = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cj)

MULTIPLES = (.5, .75, 1.0, 1.15, 1.35, 1.7, 4.0)


def pool(n_inst=60, jump=0.0, slope=-5.0, noise=.02, seed=0, threshold=.03):
    """Instances whose rollouts end further off with the push and fail past `threshold`."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_inst):
        base = rng.normal(.8, .1)
        scale = rng.uniform(.8, 1.2)
        rows.append({"task_id": 0, "demo": f"d{i}", "condition": "S", "boundary_multiple": 0.0, "success": True,
                     "target_offset_m": .005, "score": base})
        for m in MULTIPLES:
            d = .03 * m * scale
            failed = bool(d >= threshold)
            rows.append({"task_id": 0, "demo": f"d{i}", "condition": "F" if failed else "P_ok", "boundary_multiple": m,
                         "success": not failed, "target_offset_m": d,
                         "score": base + slope * d - jump * failed + rng.normal(0, noise)})
    return rows


def in_band(r):
    return abs(r["target_offset_m"] - cj.THRESHOLD_M) <= .015


@pytest.mark.parametrize("true_jump", [0.0, .1, .3])
def test_the_jump_is_recovered_with_distance_held_out(true_jump):
    est = cj.jump(pool(jump=true_jump), cj.distance_columns(), in_band, n_boot=300)
    assert est["penalty"] == pytest.approx(true_jump, abs=.03)
    assert est["ci"][0] < true_jump < est["ci"][1]


def test_a_judge_that_only_follows_distance_shows_no_jump():
    est = cj.jump(pool(jump=0, slope=-8), cj.distance_columns(), in_band, n_boot=300)
    assert est["ci"][0] < 0 < est["ci"][1]


def test_a_steep_distance_slope_is_not_mistaken_for_a_jump_when_comparing_raw_sides():
    rows = pool(jump=0, slope=-8, noise=.005)
    near = [r for r in rows if r["condition"] != "S" and in_band(r)]
    ok = np.mean([r["score"] for r in near if r["condition"] == "P_ok"])
    fail = np.mean([r["score"] for r in near if r["condition"] == "F"])
    assert ok - fail > .05  # the naive contrast credits distance with a drop
    assert abs(cj.jump(rows, cj.distance_columns(), in_band, n_boot=100)["penalty"]) < .01


def test_instance_effects_absorb_differences_between_instances():
    rows = pool(jump=.1)
    for r in rows:
        r["score"] += 10 * int(r["demo"][1:])
    assert cj.jump(rows, cj.distance_columns(), in_band, n_boot=100)["penalty"] == pytest.approx(.1, abs=.03)


def test_instances_with_one_side_only_say_nothing():
    rows = pool(n_inst=20)
    rows = [r for r in rows if r["demo"] != "d0" or r["condition"] != "P_ok"]
    assert cj.jump(rows, cj.distance_columns(), in_band, n_boot=50)["n_inst"] <= 19


def test_too_few_instances_are_marked_thin():
    est = cj.jump(pool(n_inst=4), cj.distance_columns(), in_band, n_boot=50)
    assert est["thin"] and est["n_inst"] <= 4


def test_the_unperturbed_success_takes_no_part():
    rows = pool(jump=.1)
    a = cj.jump(rows, cj.distance_columns(), in_band, n_boot=50)
    b = cj.jump([{**r, "score": r["score"] + (100 if r["condition"] == "S" else 0)} for r in rows],
                cj.distance_columns(), in_band, n_boot=50)
    assert a["penalty"] == b["penalty"]


def test_the_share_is_of_the_judges_own_drop_to_gross_failure():
    rows = pool(jump=.1)
    drop = cj.drop_to_gross(rows)
    assert drop > 0
    est = cj.with_share({"penalty": .1, "ci": [.05, .15], "n_inst": 30}, drop)
    assert est["share"] == pytest.approx(.1 / drop) and est["ci_share"][1] == pytest.approx(.15 / drop)
    assert cj.with_share({"n_inst": 2, "thin": True}, drop) == {"n_inst": 2, "thin": True}


def test_a_task_without_offsets_uses_the_multiple():
    r = {"condition": "F", "boundary_multiple": 1.15, "target_offset_m": None}
    assert cj.offset_or_multiple_columns(r) == [1.0, 0.0, 1.15]
    r = {"condition": "P_ok", "boundary_multiple": .75, "target_offset_m": .02}
    assert cj.offset_or_multiple_columns(r) == [0.0, .02, 0.0]


def test_the_judge_cell_reports_the_distance_design_only_for_spatial():
    rows = pool(jump=.1)
    a = cj.judge_cell(rows, "libero_spatial", 50)
    b = cj.judge_cell(rows, "libero_object", 50)
    assert set(a["by_distance"]) == {"1cm", "1.5cm", "2cm"} and "by_distance" not in b
    assert a["by_multiple"]["n_inst"] > 0 and a["by_multiple_distance_slope"]["n_inst"] > 0


def test_when_the_distance_leaps_a_judge_following_distance_alone_jumps_by_push_size_but_not_by_distance():
    # The object lands within 4 cm, or misses and ends past 10 cm. This judge reads distance and
    # nothing else, so the jump by push size says only that something changed at the boundary.
    rng = np.random.default_rng(0)
    rows = []
    for i in range(50):
        for m in MULTIPLES[:-1]:
            failed = m >= 1
            d = (.1 + .1 * (m - 1)) if failed else .02 + .02 * m
            rows.append({"task_id": 0, "demo": f"d{i}", "condition": "F" if failed else "P_ok", "boundary_multiple": m,
                         "success": not failed, "target_offset_m": d, "score": .9 - 2 * d + rng.normal(0, .01)})
    keep = lambda r: .5 <= r["boundary_multiple"] <= 1.7  # noqa: E731
    assert cj.jump(rows, cj.multiple_columns, keep, n_boot=100)["penalty"] > .1
    assert abs(cj.jump(rows, cj.offset_or_multiple_columns, keep, n_boot=100)["penalty"]) < .02


def test_the_push_size_slopes_differ_by_side_so_a_steep_fall_past_the_boundary_is_not_a_negative_jump():
    # Flat while the object stays in the basket, then falling fast once it is out: no step at all.
    rng = np.random.default_rng(0)
    rows = []
    for i in range(50):
        for m in MULTIPLES[:-1]:
            failed = m >= 1
            rows.append({"task_id": 0, "demo": f"d{i}", "condition": "F" if failed else "P_ok", "boundary_multiple": m,
                         "success": not failed, "target_offset_m": .02,
                         "score": .9 - (.8 * (m - 1) if failed else 0) + rng.normal(0, .01)})
    keep = lambda r: .5 <= r["boundary_multiple"] <= 1.7  # noqa: E731
    assert abs(cj.jump(rows, cj.multiple_columns, keep, n_boot=100)["penalty"]) < .02
