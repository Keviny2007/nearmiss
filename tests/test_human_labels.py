"""The human-label study: the sampler's guarantees and the analysis on raters with known behaviour."""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "analyze"))
sys.path.insert(0, str(ROOT / "scripts" / "generate"))
import human_labels as hl  # noqa: E402
import sample_label_clips as slc  # noqa: E402

BANDS = ("S", "P_ok", "near", "gross")


# ---- analysis, on a small design with known raters --------------------------

def toy_design(n=12):
    clips, instances = {}, []
    for i in range(n):
        demo = f"demo_{i}"
        s = "XY"[i % 2]
        instances.append({"suite": "spatial", "task_id": i % 3, "demo": demo, "set": s})
        for view in ("same", "best"):
            for band, mult in zip(BANDS, (0.0, 0.75, 1.15, 2.5)):
                cid = f"{view}{i}{band}"
                clips[cid] = {"suite": "spatial", "task_id": i % 3, "task": "t", "demo": demo, "view": view,
                              "band": band, "multiple": mult, "rung": mult, "traj_id": f"{demo}_{band}", "set": s,
                              "condition": "F" if band in ("near", "gross") else band,
                              "offset_m": .02 * mult if band != "S" else .005}
    block = lambda s, v: sorted(c for c, x in clips.items() if x["set"] == s and x["view"] == v)  # noqa: E731
    groups = {"A": {"block1": block("X", "same"), "block2": block("Y", "best")},
              "B": {"block1": block("Y", "same"), "block2": block("X", "best")}}
    return {"seed": 0, "instances": instances, "clips": clips, "groups": groups,
            "rater_group": {"R01": "A", "R02": "B", "R03": "A", "R04": "B"}}


def make_rater(design, code, rate, rt=4000, order_seed=0):
    g = design["groups"][design["rater_group"][code]]
    ids = g["block1"] + g["block2"]
    random.Random(order_seed).shuffle(ids)
    first = {c: rate(design["clips"][c]) for c in ids}
    return {"first": first, "second": {}, "rt": [rt] * len(ids), "pos": {c: i for i, c in enumerate(ids)},
            "meta": {"group": design["rater_group"][code], "n_trials": len(ids), "undos": 0, "screen": None}}


PERFECT = {"S": 4, "P_ok": 4, "near": 1, "gross": 1}


def test_a_perfect_ensemble_scores_one_and_a_coin_scores_about_half():
    d = toy_design(40)
    raters = {c: make_rater(d, c, lambda v: PERFECT[v["band"]]) for c in ("R01", "R02")}
    judges = {"same": {}, "best": {}}
    s = hl.analyse(d, raters, judges, {}, n_boot=50)
    h = s["suites"]["spatial/same"]["compare"]["human"]
    assert h["near"] == 1.0 and h["gross"] == 1.0 and h["gap"] == 0.0

    rng = np.random.default_rng(0)
    d2 = toy_design(400)
    raters = {c: make_rater(d2, c, lambda v: int(rng.integers(1, 5))) for c in ("R01", "R02")}
    raters = {c: {**r, "meta": {**r["meta"]}} for c, r in raters.items()}
    h = hl.compare(d2, "same", "spatial", hl.ensemble(raters, list(raters), d2)[0], {}, 50, 0)["human"]
    assert abs(h["near"] - .5) < .1


def test_an_inverted_rater_scores_below_half_and_fails_the_screen():
    d = toy_design(12)
    raters = {"R01": make_rater(d, "R01", lambda v: 5 - PERFECT[v["band"]]),
              "R02": make_rater(d, "R02", lambda v: PERFECT[v["band"]])}
    included, report = hl.screen_raters(raters, d)
    assert included == ["R02"] and report["R01"]["excluded_for"] == ["gross_screen"]


def test_the_screen_catches_fast_and_incomplete_raters():
    d = toy_design(12)
    fast = make_rater(d, "R01", lambda v: PERFECT[v["band"]], rt=400)
    partial = make_rater(d, "R02", lambda v: PERFECT[v["band"]])
    partial["first"] = dict(list(partial["first"].items())[: len(partial["first"]) // 2])
    _, report = hl.screen_raters({"R01": fast, "R02": partial}, d)
    assert report["R01"]["excluded_for"] == ["too_fast"]
    assert "incomplete" in report["R02"]["excluded_for"]


def test_z_scoring_removes_a_raters_criterion_from_the_pooled_ensemble():
    """Group B calls everything one step higher. Raw means would mix that into a pooled AUROC; z-scores don't."""
    d = toy_design(40)
    bars = {"S": 3, "P_ok": 3, "near": 1, "gross": 1}
    raters = {"R01": make_rater(d, "R01", lambda v: bars[v["band"]]),
              "R02": make_rater(d, "R02", lambda v: bars[v["band"]] + 1)}
    h = hl.compare(d, "same", "spatial", hl.ensemble(raters, list(raters), d)[0], {}, 50, 0)["human"]
    assert h["near"] == 1.0


def test_judges_are_compared_on_the_same_instances_with_the_right_sign():
    d = toy_design(30)
    raters = {c: make_rater(d, c, lambda v: PERFECT[v["band"]]) for c in ("R01", "R02")}
    human = hl.ensemble(raters, list(raters), d)[0]
    rng = np.random.default_rng(1)
    same_clips = {c: v for c, v in d["clips"].items() if v["view"] == "same"}
    # A judge at chance on near-misses and perfect on gross failures.
    weak = {c: (0.0 if v["band"] == "gross" else float(rng.uniform(.4, .6)) if v["band"] in ("S", "near") else .5)
            for c, v in same_clips.items()}
    weak_missing = dict(weak)
    weak_missing.pop(next(c for c, v in same_clips.items() if v["band"] == "near"))
    out = hl.compare(d, "same", "spatial", human, {"7b_binary": weak, "gpt55_binary": weak_missing}, 200, 0)
    j = out["judges"]["7b_binary"]
    assert abs(j["near"] - .5) < .25 and j["gross"] > .9
    assert j["human_minus_judge"]["near"]["estimate"] > 0
    assert j["human_minus_judge"]["near"]["ci"][0] > 0
    assert out["judges"]["gpt55_binary"]["n_instances"] == 29  # the instance without a score drops out
    assert out["groups"]["core"]["judges"] == ["7b_binary"] and out["groups"]["core"]["n_instances"] == 30
    # A group keeps the instances all its judges share, and people are compared on those alone.
    assert out["groups"]["api"]["n_instances"] == 29
    assert out["groups"]["api"]["human_minus_group"]["near"]["estimate"] > 0


def test_gemini_is_its_own_group_and_leaves_the_planned_api_mean_alone():
    d = toy_design(30)
    raters = {c: make_rater(d, c, lambda v: PERFECT[v["band"]]) for c in ("R01", "R02")}
    human = hl.ensemble(raters, list(raters), d)[0]
    same_clips = {c: v for c, v in d["clips"].items() if v["view"] == "same"}
    perfect = {c: PERFECT[v["band"]] for c, v in same_clips.items()}
    flat = {c: .5 for c in same_clips}
    both = hl.compare(d, "same", "spatial", human, {"gpt55_binary": flat, "gemini_binary": perfect}, 100, 0)
    alone = hl.compare(d, "same", "spatial", human, {"gpt55_binary": flat}, 100, 0)
    assert both["groups"]["gemini"]["judges"] == ["gemini_binary"]
    assert both["groups"]["api"]["judges"] == ["gpt55_binary"]
    assert both["groups"]["api"]["near"] == alone["groups"]["api"]["near"]
    assert "gemini" not in alone["groups"]


def test_the_passing_core_mean_leaves_out_a_core_judge_that_fails_the_gross_screen():
    d = toy_design(30)
    raters = {c: make_rater(d, c, lambda v: PERFECT[v["band"]]) for c in ("R01", "R02")}
    human = hl.ensemble(raters, list(raters), d)[0]
    same = {c: v for c, v in d["clips"].items() if v["view"] == "same"}
    good = {c: 1.0 if v["band"] in ("S", "P_ok") else 0.0 for c, v in same.items()}
    broken = {c: 0.6 if v["band"] == "gross" else 0.5 for c, v in same.items()}  # gross failures outscore successes
    out = hl.compare(d, "same", "spatial", human, {"7b_binary": good, "roboreward8b": broken}, 100, 0)
    assert out["judges"]["roboreward8b"]["passes_screen"] is False
    assert out["groups"]["core"]["judges"] == ["roboreward8b", "7b_binary"]
    assert out["groups"]["core_pass"]["judges"] == ["7b_binary"]
    assert out["groups"]["core"]["near"] == .75 and out["groups"]["core_pass"]["near"] == 1.0


def test_near_misses_count_as_visible_only_on_a_strict_majority():
    d = toy_design(10)
    near = [c for c, v in d["clips"].items() if v["band"] == "near" and v["view"] == "same"]
    raw = {c: [4, 4] for c, v in d["clips"].items() if v["view"] == "same"}
    raw[near[0]] = [1, 1, 1, 4]  # visible
    raw[near[1]] = [1, 4]        # a tie is not a majority
    out = hl.visible_near_misses(d, "same", "spatial", raw, {}, 20, 0)
    assert out["n_near"] == 10 and out["n_visible"] == 1


def test_call_rates_use_the_success_cut():
    d = toy_design(4)
    raw = {c: ([3, 4] if v["band"] == "S" else [2, 3]) for c, v in d["clips"].items() if v["view"] == "same"}
    out = hl.call_rates(d, "same", "spatial", raw)
    assert out["by_band"]["S"]["called_success"] == 1.0
    assert out["by_band"]["near"]["called_success"] == .5


def test_judges_are_split_by_whether_people_accept_a_pushed_success():
    d = toy_design(12)
    pushed = sorted(c for c, v in d["clips"].items() if v["band"] == "P_ok" and v["view"] == "same")
    raw = {c: [4, 4, 4] for c, v in d["clips"].items() if v["view"] == "same"}
    for c in pushed[:6]:
        raw[c] = [1, 1, 4]  # most people reject these
    # A judge that penalises only the pushed successes people reject.
    judge = {c: 1.0 for c, v in d["clips"].items() if v["view"] == "same"}
    for c in pushed[:6]:
        judge[c] = 0.0
    out = hl.accepted_pushed(d, "same", "spatial", raw, {"j": judge})
    assert out["n"] == 12 and out["n_accepted"] == 6
    assert out["judges"]["j"]["accepted"] == .5 and out["judges"]["j"]["rejected"] == 1.0


def test_disagreements_list_only_clips_where_most_people_overrule_the_simulator():
    d = toy_design(3)
    same = [c for c, v in d["clips"].items() if v["view"] == "same"]
    raw = {c: ([4, 4] if d["clips"][c]["band"] in ("S", "P_ok") else [1, 1]) for c in same}
    pushed = next(c for c in same if d["clips"][c]["band"] == "P_ok")
    gross = next(c for c in same if d["clips"][c]["band"] == "gross")
    near = next(c for c in same if d["clips"][c]["band"] == "near")
    raw[pushed], raw[gross], raw[near] = [1, 1], [4, 4], [4, 1]  # the near clip is a tie: not overruled
    out = hl.disagreements(d, "same", "spatial", raw)
    assert sorted(x["band"] for x in out) == ["P_ok", "gross"]


def test_krippendorff_matches_the_published_worked_example():
    # Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability": ordinal alpha = .815.
    data = [[1, 1, None, 1], [2, 2, 3, 2], [3, 3, 3, 3], [3, 3, 3, 3], [2, 2, 2, 2], [1, 2, 3, 4],
            [4, 4, 4, 4], [1, 1, 2, 1], [2, 2, 2, 2], [None, 5, 5, 5], [None, None, 1, 1], [None, None, 3, None]]
    units = [[x for x in row if x is not None] for row in data]
    assert hl.krippendorff_ordinal(units, [1, 2, 3, 4, 5]) == pytest.approx(.815, abs=.001)
    assert hl.krippendorff_ordinal([[1, 1], [2, 2], [3, 3]], [1, 2, 3]) == pytest.approx(1.0)


def test_load_raters_keeps_the_longest_copy_and_drops_practice_and_pilot(tmp_path):
    d = toy_design(4)
    clip = sorted(d["clips"])[0]
    other = sorted(d["clips"])[1]
    t = lambda c, b, pos, r: {"clip": c, "block": b, "pos": pos, "rating": r, "rt_ms": 3000}  # noqa: E731
    (tmp_path / "labels_R01.json").write_text(json.dumps(
        {"rater": "R01", "trials": [t(clip, 0, 0, 1), t(clip, 1, 1, 2), t(other, 1, 2, 3), t(clip, 1, 3, 4)]}))
    (tmp_path / "labels_R01_early.json").write_text(json.dumps({"rater": "R01", "trials": [t(clip, 1, 1, 1)]}))
    (tmp_path / "labels_PILOT.json").write_text(json.dumps({"rater": "PILOT", "trials": [t(clip, 1, 0, 1)]}))
    raters = hl.load_raters(tmp_path, d)
    assert list(raters) == ["R01"]
    assert raters["R01"]["first"] == {clip: 2, other: 3}  # practice dropped, first showing kept
    assert raters["R01"]["second"] == {clip: 4}


# ---- sampler ----------------------------------------------------------------

def test_spaced_order_keeps_an_instances_clips_apart():
    key = {f"{i}-{b}": i for i in range(30) for b in range(4)}
    order = slc.spaced_order(list(key), key, 6, random.Random(0))
    assert sorted(order) == sorted(key)
    last = {}
    for pos, c in enumerate(order):
        if key[c] in last:
            assert pos - last[key[c]] > 6
        last[key[c]] = pos


def test_insert_repeats_shows_each_one_twice_and_late():
    key = {f"{i}-{b}": i for i in range(30) for b in range(4)}
    rng = random.Random(1)
    base = slc.spaced_order(list(key), key, 6, rng)
    picks = base[:5]
    out = slc.insert_repeats(base, picks, key, rng)
    assert len(out) == len(base) + 5
    for c in picks:
        at = [i for i, x in enumerate(out) if x == c]
        assert len(at) == 2 and at[1] - at[0] > 30


def _rung(cond, multiple):
    return {"condition": cond, "boundary_multiple": multiple}


def test_usable_needs_every_clip_type():
    good = {0.0: _rung("S", 0.0), .75: _rung("P_ok", .75), 1.15: _rung("F", 1.15), 2.5: _rung("F", 2.5), 4.0: _rung("F", 4.0)}
    assert slc.usable(good) == (.75, [1.15], [2.5, 4.0])
    for missing in (0.0, .75, 1.15):
        assert slc.usable({k: v for k, v in good.items() if k != missing}) is None
    assert slc.usable({k: v for k, v in good.items() if k not in (2.5, 4.0)}) is None


def test_instances_scored_at_512_pixels_come_first_within_a_task_and_tasks_stay_balanced():
    candidates = {(t, f"d{i}"): None for t in range(3) for i in range(6)}
    prefer = {(t, "d0") for t in range(3)} | {(0, "d1")}
    chosen = slc.choose_instances(candidates, 6, random.Random(0), prefer=prefer)
    assert {k[0]: sum(c[0] == k[0] for c in chosen) for k in chosen} == {0: 2, 1: 2, 2: 2}
    assert prefer <= set(chosen)


def test_an_instance_counts_as_scored_at_512_only_on_rungs_that_ended_the_same_way():
    r = lambda c, m, off: {"condition": c, "boundary_multiple": m, "target_offset_m": off}  # noqa: E731
    rows = {0.0: r("S", 0.0, .01), .75: r("P_ok", .75, .02), 1.0: r("F", 1.0, .04), 1.15: r("F", 1.15, .05), 2.5: r("F", 2.5, .2)}
    render = {0.0: r("S", 0.0, .011), .75: r("P_ok", .75, .021), 1.0: r("F", 1.0, .08), 1.15: r("F", 1.15, .051), 2.5: r("F", 2.5, .2)}
    assert slc.usable_at_512(rows, render) == (.75, [1.15], [2.5])
    assert slc.usable_at_512(rows, None) is None
    render[.75] = r("F", .75, .021)  # the render's pushed rollout failed, so the pushed clip can't stand in
    assert slc.usable_at_512(rows, render) is None
    assert slc.stands_in(r("F", 1, .05), r("F", 1, .054)) and slc.stands_in(r("S", 0, None), r("S", 0, None))


def test_the_sampler_and_the_analysis_agree_on_what_stands_in():
    assert slc.STAND_IN_M == hl.STAND_IN_M


def test_a_relabelled_instance_is_placed_by_its_new_multiples_and_named_by_its_rung():
    # The first failure moved down to the .75 rung: it is now near, and .5 is the pushed success.
    rows = {0.0: _rung("S", 0.0), .25: _rung("P_ok", 1 / 3), .5: _rung("P_ok", 2 / 3), .75: _rung("F", 1.0),
            1.0: _rung("F", 4 / 3), 1.15: _rung("F", 1.15 / .75), 2.5: _rung("F", 2.5 / .75)}
    assert slc.usable(rows) == (.5, [.75, 1.0], [2.5])


def test_the_pushed_success_is_the_rung_closest_to_three_quarters_of_the_boundary():
    rows = {0.0: _rung("S", 0.0), .5: _rung("P_ok", .66), .75: _rung("P_ok", .84), 1.0: _rung("F", 1.0), 4.0: _rung("F", 4.0)}
    assert slc.usable(rows)[0] == .5


def test_tolerance_falls_midway_between_where_successes_end_and_failures_begin():
    rows = [{"task": "t", "condition": "P_ok", "target_offset_m": .01 + .019 * i / 99} for i in range(100)]
    rows += [{"task": "t", "condition": "F", "target_offset_m": .031 + .1 * i / 99} for i in range(100)]
    rows += [{"task": "no distance", "condition": "F", "target_offset_m": None}, {"task": "t", "condition": "S", "target_offset_m": .5}]
    assert slc.corrected_tolerance(rows) == {"t": 3.0}


def test_a_stray_failure_short_of_the_threshold_does_not_set_the_tolerance():
    rows = [{"task": "t", "condition": "P_ok", "target_offset_m": .02}] * 50
    rows += [{"task": "t", "condition": "F", "target_offset_m": .04}] * 50 + [{"task": "t", "condition": "F", "target_offset_m": .001}]
    assert slc.corrected_tolerance(rows) == {"t": 3.0}


REAL = ROOT / "results" / "relabeled" / slc.LABELS / "spatial" / slc.JUDGE_FILE


@pytest.fixture(scope="module")
def real():
    if not REAL.exists():
        pytest.skip("relabelled pools not present")
    return slc.build(argparse.Namespace(seed=20261108, results=ROOT / "results"))


def test_the_blind_materials_say_nothing_about_a_clips_condition(real):
    design, manifest = real
    text = json.dumps({**manifest, "question": ""})  # the question itself says "successfully"
    words = ('"S"', "P_ok", "near", "gross", "traj", "demo_", "multiple", "band", "condition", "success", "rung", "offset")
    assert [w for w in words if w in text] == []
    for c, v in manifest["clips"].items():
        media = {"video"} if design["clips"][c]["view"] == "best" else {"sheet", "row", "rows"}
        assert set(v) == media | {"task", "tol"}


def test_both_views_show_the_same_rollouts(real):
    design, _ = real
    by_view = {"same": {}, "best": {}}
    for c, v in design["clips"].items():
        if v["band"] != "practice":
            by_view[v["view"]][(v["suite"], v["task_id"], v["demo"], v["band"])] = v["traj_id"]
    assert by_view["same"] == by_view["best"] and by_view["same"]


def test_a_rater_never_sees_one_instance_in_both_views_and_every_band_is_balanced(real):
    design, manifest = real
    for code, group in design["rater_group"].items():
        plan = manifest["raters"][code]
        insts = {"same": set(), "best": set()}
        for block, view in (("block1", "same"), ("block2", "best")):
            bands = {}
            for c in plan[block]:
                v = design["clips"][c]
                assert v["view"] == view
                insts[view].add((v["suite"], v["task_id"], v["demo"]))
                bands.setdefault(v["band"], set()).add(c)
            assert len({len(s) for s in bands.values()}) == 1  # four clips per instance
        assert not insts["same"] & insts["best"]
        assert len(insts["same"] | insts["best"]) == len(design["instances"])


def test_the_two_groups_together_cover_every_clip_in_both_views(real):
    design, manifest = real
    seen = set()
    for code in ("R01", "R02"):
        seen |= set(manifest["raters"][code]["block1"]) | set(manifest["raters"][code]["block2"])
    studied = {c for c, v in design["clips"].items() if v["band"] != "practice"}
    assert seen == studied


def test_rendered_labels_agree_with_each_clips_band(real):
    design, _ = real
    for sheet in design["sheets"].values():
        assert len(sheet["rows"]) == len(sheet["success"]) == len(sheet["stored_success"])
    for c, v in design["clips"].items():
        if v["band"] in ("S", "P_ok"):
            assert v["condition"] in ("S", "P_ok")
        elif v["band"] in ("near", "gross"):
            assert v["condition"] == "F"
            assert v["multiple"] <= 1.35 if v["band"] == "near" else v["multiple"] >= 2.5
        if v["view"] == "best":
            assert v["sheet"] is None
            continue
        i = design["sheets"][v["sheet"]]["rows"].index(v["traj_id"])
        assert design["sheets"][v["sheet"]]["success"][i] == (v["condition"] != "F")


def test_no_clip_rests_on_a_label_that_depends_on_when_the_predicate_is_read(real):
    design, _ = real
    assert design["labels"] == "agreed"
    agreed = {s: {r["traj_id"]: r for r in json.loads(
        (ROOT / "results" / "relabeled" / "agreed" / s / slc.JUDGE_FILE).read_text())} for s in slc.SUITES}
    for v in design["clips"].values():
        assert (agreed[v["suite"]][v["traj_id"]]["condition"] == "F") == (v["condition"] == "F")


def test_tolerance_appears_only_in_the_better_view(real):
    design, _ = real
    for v in design["clips"].values():
        if v["view"] == "same":
            assert v["tolerance"] == ""
    placed = [v for v in design["clips"].values() if v["view"] == "best" and v["suite"] in ("spatial", "object")]
    assert placed and all("cm" in v["tolerance"] for v in placed)


def test_the_question_is_the_judges_binary_prompt_word_for_word():
    from nearmiss.scoring.base import PROMPTS
    assert slc.QUESTION in PROMPTS["binary"] and slc.QUESTION.startswith("Did the robot")


def test_every_better_view_clip_plays_as_video_under_an_opaque_name(real):
    design, manifest = real
    best = {c for c, v in design["clips"].items() if v["view"] == "best"}
    shown = {c for c, v in manifest["clips"].items() if "video" in v}
    assert shown == best
    assert all(manifest["clips"][c]["video"] == f"videos/{c}.mp4" for c in best)
    assert "x0.75" not in json.dumps(manifest)


def test_a_clip_id_changes_with_its_rollout_so_a_re_pick_cannot_reuse_a_stale_video():
    a = slc.digest("salt", "spatial", 0, "demo_0", "best", "near", "t0_demo_0_x1")
    b = slc.digest("salt", "spatial", 0, "demo_0", "best", "near", "t0_demo_0_x1.35")
    assert a != b


def test_a_512_pixel_rollout_stands_in_only_if_it_ended_the_same_way():
    clip = {"condition": "F", "offset_m": .05}
    assert hl.stands_in({"condition": "F", "target_offset_m": .054}, clip)
    assert not hl.stands_in({"condition": "F", "target_offset_m": .056}, clip)
    assert not hl.stands_in({"condition": "P_ok", "target_offset_m": .05}, clip)
    assert hl.stands_in({"condition": "F", "target_offset_m": None}, {"condition": "F", "offset_m": None})
    assert hl.stands_in({"condition": "P_ok", "target_offset_m": .01}, {"condition": "S", "offset_m": .01})


def test_judge_scores_at_the_better_view_keep_only_rollouts_that_stand_in(tmp_path):
    clips = {"a": {"view": "best", "suite": "spatial", "band": "near", "traj_id": "t1", "condition": "F", "offset_m": .05},
             "b": {"view": "best", "suite": "spatial", "band": "near", "traj_id": "t2", "condition": "F", "offset_m": .05},
             "c": {"view": "same", "suite": "spatial", "band": "near", "traj_id": "t1", "condition": "F", "offset_m": .05}}
    best = tmp_path / "relabeled" / "agreed_cam512" / "spatial"
    best.mkdir(parents=True)
    (best / "scores_j.json").write_text(json.dumps([
        {"traj_id": "t1", "score": .5, "condition": "F", "target_offset_m": .05},
        {"traj_id": "t2", "score": .5, "condition": "F", "target_offset_m": .09}]))
    same = tmp_path / "pooled_spatial"
    same.mkdir()
    (same / "scores_j.json").write_text(json.dumps([{"traj_id": "t1", "score": .7, "condition": "P_ok", "target_offset_m": .01}]))
    out = hl.judge_scores(tmp_path, {"clips": clips})
    assert out["best"]["j"] == {"a": .5}
    assert out["same"]["j"] == {"c": .7}  # the judges' own pool needs no standing in


def test_a_video_that_did_not_carry_its_label_is_left_out_and_its_ratings_with_it(tmp_path):
    d = toy_design(12)
    raters = {c: make_rater(d, c, lambda v: PERFECT[v["band"]]) for c in ("R01", "R02", "R03", "R04")}
    best = sorted(c for c, v in d["clips"].items() if v["view"] == "best")
    rep = tmp_path / "human_labels"
    rep.mkdir()
    (rep / "video_report_libero_spatial.jsonl").write_text("\n".join(
        json.dumps({"clip": c, "label_ok": c != best[0]}) for c in best) + "\n")
    report = hl.load_video_report(tmp_path)
    assert hl.unusable_videos(d, report) == [best[0]]
    assert hl.unusable_videos(d, {}) == best  # no video, no rating of it
    judges = {"same": {}, "best": {}}
    out = hl.analyse(d, raters, judges, {}, n_boot=20, unusable=[best[0]])
    assert out["design"]["videos_left_out"] == 1
    assert out["suites"]["spatial/best"]["compare"]["n_instances"] == 11


def _near_boundary(jump, n=40, seed=0):
    """Clips ending either side of 3 cm, the score falling with distance and by `jump` past it."""
    rng = np.random.default_rng(seed)
    clips, scores = {}, {}
    for i in range(n):
        for band, off in (("P_ok", rng.uniform(.015, .03)), ("near", rng.uniform(.03, .045))):
            cid = f"{i}{band}"
            clips[cid] = {"view": "same", "suite": "spatial", "band": band, "task_id": i % 4, "demo": f"d{i}",
                          "condition": "F" if band == "near" else "P_ok", "offset_m": off}
            scores[cid] = .9 - 5 * off - jump * (band == "near") + rng.normal(0, .02)
    return {"clips": clips}, scores


def test_the_step_at_the_threshold_is_found_and_distance_alone_makes_none():
    d, s = _near_boundary(.2)
    out = hl.step_at_boundary(d, "same", "spatial", s, 300, 0)
    assert abs(out["penalty"] - .2) < .05 and out["ci"][0] > 0
    d, s = _near_boundary(0.0)
    out = hl.step_at_boundary(d, "same", "spatial", s, 300, 0)
    assert out["ci"][0] < 0 < out["ci"][1]


def test_too_few_clips_either_side_gives_no_step():
    d, s = _near_boundary(.2, n=3)
    assert "penalty" not in hl.step_at_boundary(d, "same", "spatial", s, 20, 0)


def test_video_encoding_strips_metadata_and_uses_a_format_browsers_play():
    sys.path.insert(0, str(ROOT / "scripts" / "generate"))
    import importlib.util
    if importlib.util.find_spec("nearmiss.envs.libero") is None:
        pytest.skip("harness not importable")
    import render_label_videos as rv
    cmd = rv.ffmpeg_command(Path("x.mp4"))
    assert cmd[cmd.index("-c:v") + 1] == "libx264" and "yuv420p" in cmd and "+faststart" in cmd
    assert cmd[cmd.index("-map_metadata") + 1] == "-1" and "-an" in cmd


def _attempts(*outcomes):
    """A replay stub that returns the given (final, settled, offset) in turn."""
    from types import SimpleNamespace
    it = iter(outcomes)

    def once():
        final, settled, offset = next(it)
        return SimpleNamespace(success_final=final, success_settled=settled), offset
    return once


def _rv():
    sys.path.insert(0, str(ROOT / "scripts" / "generate"))
    import render_label_videos as rv
    return rv


def test_rendering_stops_at_the_first_replay_with_the_right_label_and_ending():
    rv = _rv()
    r, off, ok, same, tries = rv.best_attempt(
        _attempts((True, True, .09), (True, True, .0502), (True, True, .05)), "P_ok", .05, 6)
    assert (ok, same, tries, off) == (True, True, 2, .0502)


def test_a_replay_still_falling_at_the_end_does_not_carry_a_failures_label():
    rv = _rv()
    assert rv.assess(*_attempts((False, True, .05))(), .05, "near") == (False, True)
    assert rv.assess(*_attempts((False, False, .05))(), .05, "near") == (True, True)
    assert rv.assess(*_attempts((True, False, .05))(), .05, "S") == (False, True)


def test_after_the_last_attempt_the_closest_right_label_is_kept_and_flagged():
    rv = _rv()
    r, off, ok, same, tries = rv.best_attempt(
        _attempts((False, False, .0501), (True, True, .07), (True, True, .06)), "S", .05, 3)
    assert (ok, same, tries, off) == (True, False, 3, .06)


def test_with_no_offset_only_the_label_decides():
    rv = _rv()
    _, _, ok, same, tries = rv.best_attempt(_attempts((False, False, None), (True, True, None)), "S", None, 6)
    assert (ok, same, tries) == (True, True, 2)


def test_the_passing_core_mean_follows_the_papers_functional_set_when_given():
    d = toy_design(30)
    raters = {c: make_rater(d, c, lambda v: PERFECT[v["band"]]) for c in ("R01", "R02")}
    human = hl.ensemble(raters, list(raters), d)[0]
    same = {c: v for c, v in d["clips"].items() if v["view"] == "same"}
    good = {c: 1.0 if v["band"] in ("S", "P_ok") else 0.0 for c, v in same.items()}
    middling = {c: (1.0 if v["band"] in ("S", "P_ok") else 0.0 if v["band"] == "gross" else 0.9) for c, v in same.items()}
    judges = {"7b_binary": good, "roboreward8b_ours": middling}  # both pass the screen on these clips
    out = hl.compare(d, "same", "spatial", human, judges, 100, 0, functional={"7b_binary"})
    assert out["judges"]["roboreward8b_ours"]["passes_screen"] is True
    assert out["groups"]["core_pass"]["judges"] == ["7b_binary"]
    assert out["groups"]["core"]["judges"] == ["roboreward8b_ours", "7b_binary"]
