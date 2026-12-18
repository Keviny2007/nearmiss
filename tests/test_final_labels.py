"""Relabelling scored rollouts by how they ended (scripts/analyze/final_labels.py)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "analyze"))
_spec = importlib.util.spec_from_file_location("final_labels", ROOT / "scripts/analyze/final_labels.py")
fl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fl)


def replay(stored=True, any_step=True, final=True, settled=True, offset=.01, stored_offset=.01,
           magnitude=.1, boundary_final=.1):
    return {"stored_success": stored, "any_step": any_step, "final": final, "settled": settled,
            "offset_m": offset, "stored_offset_m": stored_offset, "magnitude": magnitude,
            "boundary_final": boundary_final}


def row(traj, cond, multiple, success, score=.5):
    return {"traj_id": traj, "task_id": 0, "demo": "demo_0", "condition": cond, "boundary_multiple": multiple,
            "success": success, "score": score}


# --- which rollouts a replay can speak for


def test_a_replay_within_a_millimetre_with_the_same_outcome_reproduces_the_stored_rollout():
    assert fl.reproduced(replay(offset=.0105, stored_offset=.01))
    assert not fl.reproduced(replay(offset=.0115, stored_offset=.01))
    assert not fl.reproduced(replay(any_step=False))


def test_with_no_offset_to_compare_the_any_step_outcome_decides():
    assert fl.reproduced(replay(offset=None, stored_offset=None))
    assert not fl.reproduced(replay(any_step=False, offset=None, stored_offset=None))


# --- the label of a stored rollout


def test_a_stored_failure_is_a_final_state_failure_whatever_the_replay_did():
    # The stored rollout never satisfied the predicate, so no replay can change that.
    q = replay(stored=False, any_step=True, final=True, offset=.05, stored_offset=.2)
    assert fl.stored_label(q, "final", .03) == (False, "stored failure")


def test_a_reproduced_success_takes_the_replays_final_label():
    assert fl.stored_label(replay(final=False, settled=True), "final", .03) == (False, "replay")
    assert fl.stored_label(replay(final=False, settled=True), "settled", .03) == (True, "replay")


def test_an_unreproduced_success_is_judged_by_its_own_stored_offset():
    q = replay(final=False, settled=False, offset=.08, stored_offset=.02)
    assert fl.stored_label(q, "final", .03) == (True, "stored offset")
    q = replay(final=True, settled=True, offset=.01, stored_offset=.05)
    assert fl.stored_label(q, "final", .03) == (False, "stored offset")


def test_an_unreproduced_success_with_no_offset_rule_has_no_label():
    q = replay(any_step=False, final=False, settled=False, offset=None, stored_offset=None)
    assert fl.stored_label(q, "final", None) == (None, "not reproduced")


def test_an_unreproduced_failure_past_the_rule_is_a_settled_failure():
    q = replay(stored=False, any_step=False, final=False, settled=True, offset=.05, stored_offset=.2)
    assert fl.stored_label(q, "settled", .03) == (False, "stored offset")


def test_an_unreproduced_failure_short_of_the_rule_has_no_settled_label():
    # It could have landed in the goal a moment later, and only the replay could say.
    q = replay(stored=False, any_step=False, final=False, settled=True, offset=.05, stored_offset=.02)
    assert fl.stored_label(q, "settled", .03) == (None, "not reproduced")
    assert fl.stored_label(q, "settled", None) == (None, "not reproduced")


def test_agreed_drops_rollouts_still_moving_when_the_episode_stopped():
    falling = replay(stored=False, any_step=False, final=False, settled=True, offset=.05, stored_offset=.05)
    assert fl.stored_label(falling, "agreed", .08)[0] is None
    landed = replay(final=True, settled=True)
    assert fl.stored_label(landed, "agreed", .08) == (True, "replay")
    missed = replay(stored=False, any_step=False, final=False, settled=False, offset=.2, stored_offset=.2)
    assert fl.stored_label(missed, "agreed", .08) == (False, "stored failure")


# --- the first failure


def test_no_label_changes_means_no_rebasing_even_with_a_stray_failure_below_the_boundary():
    # Replay noise put a failure at .5; the paper's bands keep it where it is.
    rungs = [(.5, False, False), (.75, True, True), (1.0, False, False), (1.15, False, False)]
    assert fl.first_failure(rungs) == 1.0


def test_a_success_that_became_a_failure_below_the_boundary_moves_the_first_failure_down():
    rungs = [(.25, True, True), (.5, True, False), (.75, True, False), (1.0, False, False)]
    assert fl.first_failure(rungs) == .5


def test_a_success_turned_failure_above_the_boundary_does_not_move_it():
    rungs = [(.75, True, True), (1.0, False, False), (1.15, True, False)]
    assert fl.first_failure(rungs) == 1.0


def test_failures_that_turned_into_successes_move_the_first_failure_up():
    rungs = [(.75, True, True), (1.0, False, True), (1.15, False, True), (1.35, False, False), (1.7, False, False)]
    assert fl.first_failure(rungs) == 1.35


def test_a_failure_that_lands_above_a_rung_still_failing_leaves_the_boundary_alone():
    rungs = [(1.0, False, False), (1.15, False, True), (1.35, False, False)]
    assert fl.first_failure(rungs) == 1.0


def test_nothing_failing_any_more_means_there_is_no_first_failure():
    rungs = [(1.0, False, True), (1.15, False, True)]
    assert fl.first_failure(rungs) is None


# --- one instance


def instance():
    rows = [row("s", "S", 0.0, True, .9), row("a", "P_ok", .5, True, .8), row("b", "P_ok", .75, True, .7),
            row("c", "F", 1.0, False, .6), row("d", "F", 1.35, False, .5), row("e", "F", 2.5, False, .1)]
    replays = {"s": replay(), "a": replay(), "b": replay(final=False, settled=False),
               "c": replay(stored=False, any_step=False, final=False, settled=False, offset=.05, stored_offset=.05),
               "d": replay(stored=False, any_step=False, final=False, settled=False, offset=.06, stored_offset=.06),
               "e": replay(stored=False, any_step=False, final=False, settled=False, offset=.2, stored_offset=.2)}
    return rows, replays


def test_a_pushed_success_that_left_the_goal_becomes_the_new_first_failure():
    rows, replays = instance()
    new, stats = fl.relabel_instance(rows, replays, "final", .03)
    by = {r["traj_id"]: r for r in new}
    assert by["b"]["condition"] == "F" and by["b"]["boundary_multiple"] == 1.0
    assert by["a"]["condition"] == "P_ok" and by["a"]["boundary_multiple"] == pytest.approx(.5 / .75, abs=1e-5)
    assert by["c"]["boundary_multiple"] == pytest.approx(1 / .75, abs=1e-5)
    assert by["e"]["boundary_multiple"] == pytest.approx(2.5 / .75, abs=1e-5)
    assert by["s"]["condition"] == "S" and by["b"]["stored_condition"] == "P_ok" and by["b"]["stored_multiple"] == .75
    assert stats["success to failure"] == 1 and stats["instances rebased"] == 1


def test_scores_never_change():
    rows, replays = instance()
    new, _ = fl.relabel_instance(rows, replays, "final", .03)
    assert {r["traj_id"]: r["score"] for r in new} == {r["traj_id"]: r["score"] for r in rows}


def test_input_rows_are_left_alone():
    rows, replays = instance()
    before = [dict(r) for r in rows]
    fl.relabel_instance(rows, replays, "final", .03)
    assert rows == before


def test_an_untouched_instance_keeps_its_exact_multiples():
    rows, replays = instance()
    replays["b"] = replay()
    new, stats = fl.relabel_instance(rows, replays, "final", .03)
    assert {r["traj_id"]: r["boundary_multiple"] for r in new} == {r["traj_id"]: r["boundary_multiple"] for r in rows}
    assert "instances rebased" not in stats


def test_an_instance_whose_base_did_not_end_in_success_is_dropped():
    rows, replays = instance()
    replays["s"] = replay(final=False, settled=False)
    new, stats = fl.relabel_instance(rows, replays, "final", .03)
    assert new == [] and stats["instances without a success anchor"] == 1


def test_rollouts_without_a_label_are_dropped_and_counted():
    rows, replays = instance()
    replays["c"] = replay(stored=False, any_step=True, final=True, settled=True, offset=.01, stored_offset=.02)
    new, stats = fl.relabel_instance(rows, replays, "settled", .03)
    assert "c" not in {r["traj_id"] for r in new} and stats["rows without a label"] == 1


def test_a_still_falling_failure_becomes_a_success_under_the_settled_label():
    rows, replays = instance()
    replays["b"] = replay()
    replays["c"] = replay(stored=False, any_step=False, final=False, settled=True, offset=.05, stored_offset=.05)
    new, stats = fl.relabel_instance(rows, replays, "settled", .03)
    by = {r["traj_id"]: r for r in new}
    assert by["c"]["condition"] == "P_ok" and by["c"]["boundary_multiple"] == pytest.approx(1 / 1.35, abs=1e-5)
    assert by["d"]["condition"] == "F" and by["d"]["boundary_multiple"] == 1.0
    assert by["e"]["boundary_multiple"] == pytest.approx(2.5 / 1.35, abs=1e-5)  # no longer gross
    assert stats["failure to success"] == 1


def test_the_bisected_rebase_divides_every_magnitude_by_the_re_bisected_boundary():
    rows, replays = instance()
    for k, m in (("s", 0), ("a", .05), ("b", .075), ("c", .1), ("d", .135), ("e", .25)):
        replays[k]["magnitude"] = m
    replays["s"]["boundary_final"] = .08
    new, _ = fl.relabel_instance(rows, replays, "final", .03, rebase="bisected")
    by = {r["traj_id"]: r for r in new}
    assert by["c"]["boundary_multiple"] == pytest.approx(1.25)
    assert by["b"]["condition"] == "F" and by["b"]["boundary_multiple"] == pytest.approx(.9375)
    assert by["e"]["boundary_multiple"] == pytest.approx(3.125)


def test_the_bisected_rebase_needs_a_boundary():
    rows, replays = instance()
    replays["s"]["boundary_final"] = None
    new, stats = fl.relabel_instance(rows, replays, "final", .03, rebase="bisected")
    assert new == [] and stats["instances without a final-state boundary"] == 1


# --- across instances


def test_relabel_handles_instances_separately():
    rows, replays = instance()
    other = [{**r, "demo": "demo_1", "traj_id": "x" + r["traj_id"]} for r in rows]
    replays |= {"x" + k: dict(v) for k, v in replays.items()}
    replays["xb"] = replay()
    new, stats = fl.relabel(rows + other, replays, "final", .03)
    by = {r["traj_id"]: r for r in new}
    assert by["c"]["boundary_multiple"] != 1.0 and by["xc"]["boundary_multiple"] == 1.0
    assert stats["instances kept"] == 2 and stats["instances rebased"] == 1


def test_pushed_success_auroc_pairs_each_push_with_its_own_success_and_respects_the_band():
    rows = [row("s", "S", 0.0, True, .9), row("a", "P_ok", .5, True, .1), row("b", "P_ok", .75, True, .95),
            row("c", "F", 1.0, False, .2)]
    assert fl.pushed_success_auroc(rows)["n_rows"] == 2
    band = fl.pushed_success_auroc(rows, .65, .85)
    assert band["n_rows"] == 1 and band["auroc"] == 0.0
    assert fl.pushed_success_auroc(rows, 2, 3) == {"auroc": None, "n_rows": 0, "n_inst": 0}


# --- the pools relabelled after the main ones: direction/timing/wrist and LIBERO-Long


def write_replays(path, pool, task_id, demo, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps({"pool": pool, "task_id": task_id, "demo": demo, "rows": rows,
                            "stored_boundary": .1, "boundary_final": .1}) + "\n")


FAILED = dict(stored=False, any_step=False, final=False, settled=False)


def test_only_instances_whose_every_rollout_was_replayed_are_kept():
    rows = [row("t0_demo_0_S", "S", 0, True), row("t0_demo_0_x1", "F", 1.0, False),
            {**row("t0_demo_1_S", "S", 0, True), "demo": "demo_1"},
            {**row("t0_demo_1_x1", "F", 1.0, False), "demo": "demo_1"}]
    replays = {"t0_demo_0_S": replay(), "t0_demo_0_x1": replay(**FAILED), "t0_demo_1_S": replay()}
    assert [r["traj_id"] for r in fl.restrict_to_replayed(rows, replays)] == ["t0_demo_0_S", "t0_demo_0_x1"]


def test_a_scored_rollout_with_no_replay_stops_the_relabelling(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "scores_7b_binary.json").write_text(json.dumps([row("t0_demo_0_S", "S", 0, True)]))
    with pytest.raises(AssertionError):
        fl.relabel_dir(src, tmp_path / "dst", {}, "final", None)


def test_long_pools_are_relabelled_on_their_replayed_instances_only(tmp_path, monkeypatch):
    scores = tmp_path / "scores"
    scores.mkdir()
    rows = [row("t0_demo_0_S", "S", 0, True), row("t0_demo_0_x0.5", "P_ok", .5, True),
            row("t0_demo_0_x1", "F", 1.0, False), {**row("t0_demo_9_S", "S", 0, True), "demo": "demo_9"}]
    (scores / "scores_7b_binary.json").write_text(json.dumps(rows))
    reps = tmp_path / "replays"
    none = dict(offset=None, stored_offset=None)
    write_replays(reps / "pool_0.jsonl", "pool", 0, "demo_0", [
        {"traj_id": "t0_demo_0_S", **replay(**none)},
        {"traj_id": "t0_demo_0_x0.5", **replay(final=False, settled=False, **none)},
        {"traj_id": "t0_demo_0_x1", **replay(**FAILED, **none)}])
    monkeypatch.setattr(fl, "LONG", {"long": (str(scores), "pool")})
    out = tmp_path / "out"
    fl.write_long(None, reps, out, root=tmp_path)
    fl.write_long("final", reps, out, root=tmp_path)
    stored = json.loads((out / "submitted_long" / "long" / "scores_7b_binary.json").read_text())
    new = {r["traj_id"]: r for r in json.loads((out / "final_long" / "long" / "scores_7b_binary.json").read_text())}
    assert stored == rows[:3]
    assert set(new) == {"t0_demo_0_S", "t0_demo_0_x0.5", "t0_demo_0_x1"}
    assert new["t0_demo_0_x0.5"]["condition"] == "F" and new["t0_demo_0_x0.5"]["boundary_multiple"] == 1.0


def test_variant_pools_read_their_own_replays_not_the_main_pools(tmp_path, monkeypatch):
    results = tmp_path / "results"
    (results / "dir_mx_spatial").mkdir(parents=True)
    rows = [row("t0_demo_0_S", "S", 0, True), row("t0_demo_0_x1", "F", 1.0, False)]
    (results / "dir_mx_spatial" / "scores_7b_binary.json").write_text(json.dumps(rows))
    reps = tmp_path / "replays"
    # The main pool has rollouts with the same ids that ended differently; they must not be read.
    write_replays(reps / "libero_spatial_0.jsonl", "libero_spatial", 0, "demo_0", [
        {"traj_id": "t0_demo_0_S", **replay(final=False, settled=False)}, {"traj_id": "t0_demo_0_x1", **replay(**FAILED)}])
    write_replays(reps / "libero_spatial_dir_mx_0-1-2-3-4.jsonl", "libero_spatial_dir_mx", 0, "demo_0", [
        {"traj_id": "t0_demo_0_S", **replay()}, {"traj_id": "t0_demo_0_x1", **replay(**FAILED)}])
    monkeypatch.setattr(fl, "VARIANT_POOLS", ("dir_mx",))
    stats = fl.write_variant_pools("final", reps, tmp_path / "out", results=results)
    new = json.loads((tmp_path / "out" / "final_dir_mx" / "spatial" / "scores_7b_binary.json").read_text())
    assert [r["traj_id"] for r in new] == ["t0_demo_0_S", "t0_demo_0_x1"]
    assert stats == {"dir_mx/spatial": {**stats["dir_mx/spatial"], "instances kept": 1, "rows": 2}}
