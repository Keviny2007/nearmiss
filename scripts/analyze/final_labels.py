#!/usr/bin/env python3
"""The headline numbers under success labels that read how a rollout ended (rebuttal).

Every LIBERO pool called a rollout a success if the task's predicate held at any
step, so an object carried through the goal and left far away still counted. Stored
frames and scores are unchanged here; only the labels are restated, from the replays
in results/final_labels (scripts/generate/final_state_labels.py):

    final    the predicate on the last step, the state the last rendered frame shows
    settled  the predicate after an idle tail, once whatever was moving has landed
    agreed   only rollouts on which final and settled agree; the others are dropped

A stored failure never satisfied the predicate, so it is a failure by the final label
without any replay. Everything else needs the replay to speak for the stored rollout,
and replays aren't bit-identical, so a replay's label carries over only if it
reproduced the stored rollout: the same any-step outcome and, where the task has a
target offset, a final offset within 1 mm. A rollout that wasn't reproduced is judged
by its own stored offset where that predicts the predicate (Spatial and Object; see
OFFSET_RULE). Any other rollout has no label and is dropped.

Instances are re-expressed against their new first failure only if one of their own
rollouts changed label, so that replay noise can't move an instance that no label
touches. `rebase="bisected"` instead divides by the boundary re-bisected on the final
label, which has finer resolution but carries the noise between scenes.

Output: results/relabeled/<variant>/<suite>/scores_<judge>.json, which the existing
analyses can read as they read results/pooled_*, and results/final_labels_summary.json.
The same for the 512-pixel re-render (<variant>_cam512), the direction, timing and wrist
pools (<variant>_<pool>/<suite>), and LIBERO-Long's replayed instances
(<variant>_long/<pool>, with submitted_long holding the stored labels on the same instances).
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analyze"))
import core_judge_set as cjs  # noqa: E402
import expanded_tasks as et  # noqa: E402
import h3_experiment as h3  # noqa: E402
from nearmiss import metrics  # noqa: E402
from nearmiss.config import GROSS_MIN_MULT, NEAR_MAX_MULT  # noqa: E402

SUITES = {"libero_spatial": ("spatial", ["libero_spatial", "libero_spatial_ext"]),
          "libero_object": ("object", ["libero_object", "libero_object_ext"]),
          "libero_goal": ("goal", ["libero_goal", "libero_goal_ext"])}
REPRODUCED_M = 0.001
# For a rollout that wasn't reproduced: a stored success ending below this offset counts
# as ending in success, and anything at or beyond it as a failure. Checked on rollouts
# that were reproduced, where the replay's label is known. Stored successes: agrees with
# the final label on 96.9% (Spatial, the predicate's 3 cm) and 99.2% (Object, wide enough
# to cover the basket's region). Stored failures past it: wrong about the settled label
# on 0.8% (Spatial) and 2.1% (Object).
OFFSET_RULE = {"libero_spatial": 0.03, "libero_object": 0.08}
# gemini_* is Gemini 4 Argon, added on 2026-11-11 as a third API family (reviewer 6T2i, Q4).
API_JUDGES = ["gpt55_binary", "gpt55_zs", "claude_binary", "claude_zs", "gemini_binary", "gemini_zs"]
JUDGES = et.ALL + API_JUDGES
# name: (label, rebase)
VARIANTS = {"final": ("final", "rungs"), "settled": ("settled", "rungs"), "agreed": ("agreed", "rungs"),
            "final_bisected": ("final", "bisected")}
# The rebuttal's other push directions, push timings and wrist camera (rebuttal_checks.py, variants). Their
# rollouts were generated in November with these replays, and every scored rollout's stored outcome matches.
VARIANT_POOLS = ("dir_mx", "dir_py", "ramp25", "ramp75", "wrist")
# LIBERO-Long as the paper scores it, 93 instances per pool, scored in July: {name: (score folder, replayed pool)}.
# Only the 31 instances of the July pools still on the cluster (tasks 0-5) have the rollouts that were scored.
# data/scripted/libero_10_r2 was regenerated on 2026-11-07, and its rollouts are not the scored ones (22 of the
# other 62 instances disagree on a stored outcome, and identity can be checked by offset for only 2 of the rest);
# libero_10_trunc_r2 no longer exists. So LIBERO-Long is relabelled on those 31 instances only.
LONG = {"libero_10": ("results/ladder_10_r2", "libero_10"),
        "libero_10_trunc": ("results/ladder_10_trunc_r2", "libero_10_trunc")}


def load_replays(root: Path, pools: list[str]) -> dict[str, dict]:
    """{traj_id: replay row, with its instance's boundaries} for the given pools."""
    out = {}
    for pool in pools:
        for path in sorted(root.glob(f"{pool}_[0-9]*.jsonl")):
            for line in path.open():
                d = json.loads(line)
                for r in d["rows"]:
                    assert r["traj_id"] not in out, (pool, r["traj_id"])
                    out[r["traj_id"]] = {**r, "pool": pool, "stored_boundary": d["stored_boundary"],
                                         "boundary_final": d["boundary_final"]}
    return out


def reproduced(q: dict) -> bool:
    """Did this replay reproduce the stored rollout, as far as can be told?"""
    if bool(q["any_step"]) != bool(q["stored_success"]):
        return False
    if q["offset_m"] is None or q["stored_offset_m"] is None:
        return True
    return abs(q["offset_m"] - q["stored_offset_m"]) < REPRODUCED_M


def stored_label(q: dict, label: str, rule_m: float | None) -> tuple[bool | None, str]:
    """(success by this label, where that came from) for the stored rollout. None if unknowable."""
    if label == "agreed":
        final, src = stored_label(q, "final", rule_m)
        settled, _ = stored_label(q, "settled", rule_m)
        return (final, src) if (final is not None and final == settled) else (None, "final and settled differ")
    if label == "final" and not q["stored_success"]:
        return False, "stored failure"
    if reproduced(q):
        return bool(q[label]), "replay"
    if rule_m is not None and q["stored_offset_m"] is not None:
        if q["stored_success"]:
            return bool(q["stored_offset_m"] < rule_m), "stored offset"
        if q["stored_offset_m"] >= rule_m:
            return False, "stored offset"
    return None, "not reproduced"


def first_failure(rungs: list[tuple[float, bool, bool | None]]) -> float | None:
    """The multiple to divide by, from (stored multiple, stored success, new label) of each rung.

    1.0 unless a rung changed label. A success that became a failure below the boundary
    moves the first failure down to it. If failures became successes, the first failure
    moves up to the lowest rung at or above the boundary that still fails; None if none does.
    """
    down = [m for m, stored, new in rungs if stored and new is False and m < 1.0]
    if down:
        return min(down)
    if any(not stored and new is True for _, stored, new in rungs):
        failing = [m for m, _, new in rungs if new is False and m >= 1.0]
        return min(failing) if failing else None
    return 1.0


def relabel_instance(rows: list[dict], replays: dict[str, dict], label: str, rule_m: float | None,
                     rebase: str = "rungs") -> tuple[list[dict], dict]:
    """One instance's scored rows under the new label; empty if its base didn't end in success."""
    stats = collections.Counter()
    labels = {r["traj_id"]: stored_label(replays[r["traj_id"]], label, rule_m) for r in rows}
    for _, src in labels.values():
        stats[f"source: {src}"] += 1
    s = next((r for r in rows if r["condition"] == "S"), None)
    if s is None or labels[s["traj_id"]][0] is not True:
        stats["instances without a success anchor"] += 1
        return [], stats
    rungs = [r for r in rows if r["condition"] != "S"]
    first = 1.0
    if rebase == "rungs":
        first = first_failure([(r["boundary_multiple"], bool(r["success"]), labels[r["traj_id"]][0]) for r in rungs])
        bisected = None
    else:
        bisected = replays[s["traj_id"]]["boundary_final"]
        if bisected is None and any(r["condition"] != "S" for r in rows):
            stats["instances without a final-state boundary"] += 1
            return [], stats
    stats["instances kept"] += 1
    if first != 1.0:
        stats["instances rebased"] += 1
    out = [{**s, "stored_condition": "S", "stored_multiple": 0.0, "label_source": labels[s["traj_id"]][1]}]
    for r in rungs:
        new, src = labels[r["traj_id"]]
        if new is None:
            stats["rows without a label"] += 1
            continue
        m = r["boundary_multiple"]
        stats["success to failure"] += int(bool(r["success"]) and not new)
        stats["failure to success"] += int(not r["success"] and new)
        if rebase == "bisected":
            multiple = replays[r["traj_id"]]["magnitude"] / bisected
        else:
            multiple = m / first if first else m
        out.append({**r, "condition": "P_ok" if new else "F", "success": new,
                    "boundary_multiple": round(multiple, 6), "stored_condition": r["condition"],
                    "stored_multiple": m, "label_source": src})
    return out, stats


def relabel(rows: list[dict], replays: dict[str, dict], label: str, rule_m: float | None,
            rebase: str = "rungs") -> tuple[list[dict], dict]:
    """All of a judge's rows under the new label."""
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["task_id"], r["demo"])].append(r)
    out, stats = [], collections.Counter()
    for key in sorted(by):
        new, st = relabel_instance(by[key], replays, label, rule_m, rebase)
        out += new
        stats.update(st)
    return out, dict(stats)


def write_variant(name: str, replay_dir: Path, out_dir: Path) -> dict:
    label, rebase = VARIANTS[name]
    stats = {}
    for suite, (short, pools) in SUITES.items():
        replays = load_replays(replay_dir, pools)
        d = out_dir / name / short
        d.mkdir(parents=True, exist_ok=True)
        for j in JUDGES:
            rows = json.loads((ROOT / et.POOLED[suite] / f"scores_{j}.json").read_text())
            new, st = relabel(rows, replays, label, OFFSET_RULE.get(suite), rebase)
            (d / f"scores_{j}.json").write_text(json.dumps(new))
            if j == "7b_binary":
                stats[suite] = {**st, "rows": len(new), "near": h3.rung_metrics(new)["n_near"],
                                "gross": h3.rung_metrics(new)["n_gross"]}
    return stats


def write_cam512(name: str, replay_dir: Path, out_dir: Path) -> dict:
    """The same relabelling of the 512-pixel re-render, whose rollouts are its own."""
    label, rebase = VARIANTS[name]
    stats = {}
    for suite, (short, _) in SUITES.items():
        replays = load_replays(replay_dir, [f"{suite}_cam512"])
        d = out_dir / f"{name}_cam512" / short
        d.mkdir(parents=True, exist_ok=True)
        for path in sorted((ROOT / "results" / f"cam512_{short}").glob("scores_*.json")):
            new, st = relabel(json.loads(path.read_text()), replays, label, OFFSET_RULE.get(suite), rebase)
            (d / path.name).write_text(json.dumps(new))
            if path.name == "scores_7b_binary.json":
                stats[suite] = {**st, "rows": len(new)}
    return stats


def restrict_to_replayed(rows: list[dict], replays: dict[str, dict]) -> list[dict]:
    """Rows of the instances whose every rollout was replayed. A partly replayed instance is left out whole."""
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["task_id"], r["demo"])].append(r)
    return [r for rs in by.values() if all(x["traj_id"] in replays for x in rs) for r in rs]


def relabel_dir(src: Path, dst: Path, replays: dict[str, dict], label: str | None, rule_m: float | None,
                rebase: str = "rungs", only_replayed: bool = False) -> dict:
    """Every score file in src, relabelled into dst; label None copies the stored labels. Stats from 7b_binary."""
    dst.mkdir(parents=True, exist_ok=True)
    stats = {}
    for path in sorted(src.glob("scores_*.json")):
        rows = json.loads(path.read_text())
        if only_replayed:
            rows = restrict_to_replayed(rows, replays)
        missing = sorted({r["traj_id"] for r in rows} - set(replays))
        assert not missing, (str(path), missing[:5])
        if label is None:
            new, st = rows, {"instances kept": len({(r["task_id"], r["demo"]) for r in rows})}
        else:
            new, st = relabel(rows, replays, label, rule_m, rebase)
        (dst / path.name).write_text(json.dumps(new))
        if path.name == "scores_7b_binary.json":
            stats = {**st, "rows": len(new)}
    return stats


def write_variant_pools(name: str, replay_dir: Path, out_dir: Path, results: Path = ROOT / "results") -> dict:
    """The direction, timing and wrist pools under this label: <out_dir>/<name>_<pool>/<suite>/."""
    label, rebase = VARIANTS[name]
    stats = {}
    for v in VARIANT_POOLS:
        for suite, (short, _) in SUITES.items():
            src = results / f"{v}_{short}"
            if src.exists():
                stats[f"{v}/{short}"] = relabel_dir(src, out_dir / f"{name}_{v}" / short,
                                                    load_replays(replay_dir, [f"{suite}_{v}"]), label,
                                                    OFFSET_RULE.get(suite), rebase)
    return stats


def write_long(name: str | None, replay_dir: Path, out_dir: Path, root: Path = ROOT) -> dict:
    """LIBERO-Long's replayed instances under this label, or under the stored labels if name is None:
    <out_dir>/<name or "submitted">_long/<pool>/. There is no offset rule, so a rollout the replay did not
    reproduce has no label."""
    label, rebase = VARIANTS[name] if name else (None, "rungs")
    stats = {}
    for pool, (src, replayed) in LONG.items():
        stats[pool] = relabel_dir(root / src, out_dir / f"{name or 'submitted'}_long" / pool,
                                  load_replays(replay_dir, [replayed]), label, None, rebase, only_replayed=True)
    return stats


def pushed_success_auroc(rows: list[dict], lo: float = 0.0, hi: float = 99.0) -> dict:
    """Unperturbed success against pushed rollouts that also succeeded, in a band of multiples."""
    S = {(r["task_id"], r["demo"]): r["score"] for r in rows if r["condition"] == "S"}
    p = [r for r in rows if r["condition"] == "P_ok" and (r["task_id"], r["demo"]) in S
         and lo <= r["boundary_multiple"] <= hi]
    if not p:
        return {"auroc": None, "n_rows": 0, "n_inst": 0}
    return {"auroc": float(metrics.auroc([S[(r["task_id"], r["demo"])] for r in p], [r["score"] for r in p])),
            "n_rows": len(p), "n_inst": len({(r["task_id"], r["demo"]) for r in p})}


def judge_job(job: tuple[str, str, str, str]) -> tuple[str, str, str, dict]:
    variant, suite, judge, d = job
    rows = json.loads((ROOT / d / f"scores_{judge}.json").read_text())
    cell = et.judge_cell(rows, judge)
    cell["pushed_all"] = pushed_success_auroc(rows)
    cell["pushed_075_band"] = pushed_success_auroc(rows, .65, .85)
    return variant, suite, judge, cell


def analyse(out_dir: Path, processes: int) -> dict:
    jobs = []
    dirs = {"submitted": {s: et.POOLED[s] for s in SUITES}}
    for name in VARIANTS:
        dirs[name] = {s: str((out_dir / name / SUITES[s][0]).relative_to(ROOT)) for s in SUITES}
    for name, by_suite in dirs.items():
        for suite, d in by_suite.items():
            jobs += [(name, suite, j, d) for j in JUDGES]
    cells = collections.defaultdict(lambda: collections.defaultdict(dict))
    with Pool(processes) as pool:
        for i, (variant, suite, judge, cell) in enumerate(pool.imap_unordered(judge_job, jobs), 1):
            cells[variant][suite][judge] = cell
            if i % 20 == 0:
                print(f"  {i}/{len(jobs)} judge cells", flush=True)
    out = {}
    for name, by_suite in dirs.items():
        out[name] = {"suites": {}, "tasks": et.task_grid(by_suite)}
        out[name]["tasks_within"] = {s: et.task_grid({s: d}) for s, d in by_suite.items()}
        for suite, d in by_suite.items():
            summary = et.summarise({j: cells[name][suite][j] for j in et.ALL})
            out[name]["suites"][suite] = {"dir": d, "judges": cells[name][suite], "summary": summary}
    return out


def analyse_long(out_dir: Path, processes: int) -> dict:
    """LIBERO-Long's replayed instances, judge by judge, under the stored labels and each relabelling."""
    jobs = [(name, pool, p.stem.removeprefix("scores_"), str(out_dir / f"{name}_long" / pool))
            for name in ["submitted", *VARIANTS] for pool in LONG
            for p in sorted((out_dir / f"{name}_long" / pool).glob("scores_*.json"))]
    cells = collections.defaultdict(lambda: collections.defaultdict(dict))
    with Pool(processes) as workers:
        for name, pool, judge, cell in workers.imap_unordered(judge_job, jobs):
            cells[name][pool][judge] = cell
    return {name: {pool: {"judges": dict(c), "summary": et.summarise(c)} for pool, c in by.items()}
            for name, by in cells.items()}


def report_long(res: dict, moves: dict) -> None:
    print("\nLIBERO-Long label moves (7b_binary's rows)")
    for name, by in moves.items():
        for pool, st in by.items():
            print(f"  {name:15}{pool:16}" + "  ".join(f"{k}={v}" for k, v in sorted(st.items())))
    print("\nLIBERO-Long, the instances whose scored rollouts were replayed: near / gross / gap; best-of-3")
    for pool in LONG:
        for name in ["submitted", *VARIANTS]:
            c = res[name][pool]
            h, sel, cells = c["summary"]["h1"], c["summary"]["selection"], c["judges"]
            print(f"  {pool:16}{name:15} inst {cells['7b_binary']['n_inst']:>3}  near rows {cells['7b_binary']['n_near']:>3}"
                  f"  gross {cells['7b_binary']['n_gross']:>3}  near<gross {h['near_below_gross']}/{len(h['functional'])}"
                  f"  CI>0 {h['gap_ci_above_zero']}/{len(h['functional'])}  gap {h['gap_min']:.3f}–{h['gap_max']:.3f}"
                  f"  median {h['gap_median']:.3f}  erased {1 - sel['kept_of_means']:.0%}"
                  f"  sig {sel['n_significant_loss']}/{len(sel['judges'])}")


def report(res: dict, stats: dict) -> None:
    print("\nHow labels moved (one judge's rows; other judges match but for dropped API rows)")
    for name, by_suite in stats.items():
        for suite, st in by_suite.items():
            print(f"  {name:15}{suite:16}" + "  ".join(f"{k}={v}" for k, v in sorted(st.items())))
    print("\nFigure judges passing the screen: near / gross / gap; best-of-3; pushed success")
    print(f"{'':16}{'':16}{'near<gross':>11}{'CI>0':>6}{'gap range':>16}{'median':>8}{'near rows':>10}{'gross':>7}"
          f"{'erased':>8}{'sig':>7}{'n sel':>7}{'S>P@.75':>9}{'S>P all':>9}")
    for suite in SUITES:
        for name, v in res.items():
            c = v["suites"][suite]
            h, sel, cells = c["summary"]["h1"], c["summary"]["selection"], c["judges"]
            core = [j for j in sel["judges"]]
            pok = [cells[j]["pushed_075_band"]["auroc"] for j in core if cells[j]["pushed_075_band"]["auroc"] is not None]
            pall = [cells[j]["pushed_all"]["auroc"] for j in core if cells[j]["pushed_all"]["auroc"] is not None]
            n_sel = statistics.median(cells[j]["selection"]["n_inst"] for j in core) if core else 0
            print(f"{suite:16}{name:16}{h['near_below_gross']:>8}/{len(h['functional'])}"
                  f"{h['gap_ci_above_zero']:>4}/{len(h['functional'])}"
                  f"{h['gap_min']:>9.3f}–{h['gap_max']:.3f}{h['gap_median']:>8.3f}"
                  f"{cells['7b_binary']['n_near']:>10}{cells['7b_binary']['n_gross']:>7}"
                  f"{1 - sel['kept_of_means']:>8.0%}{sel['n_significant_loss']:>4}/{len(sel['judges'])}{n_sel:>7.0f}"
                  f"{np.mean(pok) if pok else float('nan'):>9.3f}{np.mean(pall) if pall else float('nan'):>9.3f}")
    print("\nAPI judges: gap [CI] and best-of-3 drop, by suite")
    for suite in SUITES:
        for name, v in res.items():
            cells = v["suites"][suite]["judges"]
            bits = []
            for j in API_JUDGES:
                c = cells[j]
                sel = c["selection"]
                drop = f"{sel['drop']:+.2f}{'*' if sel['drop_ci'][1] < 0 else ''}" if "drop" in sel else "n/a"
                bits.append(f"{j}: {c['gap'][0]:+.3f} [{c['gap'][1]:+.3f},{c['gap'][2]:+.3f}] {drop}")
            print(f"  {suite:16}{name:16}" + " | ".join(bits))
    print("\nTask vs judge variance in near-miss AUROC (core judges)")
    for name, v in res.items():
        t = v["tasks"]
        within = "  ".join(f"{s.removeprefix('libero_')} {u['task_to_judge_ratio']:.1f}x" for s, u in v["tasks_within"].items())
        print(f"  {name:16}{t['n_tasks']:>3} tasks  task {t['var_task']:.0%}  judge {t['var_judge']:.0%}"
              f"  ratio {t['task_to_judge_ratio']:.1f}  within: {within}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--replays", type=Path, default=ROOT / "results/final_labels")
    p.add_argument("--out", type=Path, default=ROOT / "results/relabeled")
    p.add_argument("--processes", type=int, default=6)
    p.add_argument("--summary", type=Path, default=ROOT / "results/final_labels_summary.json")
    p.add_argument("--relabel-only", action="store_true", help="write the relabelled pools and stop")
    p.add_argument("--extra-only", action="store_true",
                   help="only the direction/timing/wrist pools and LIBERO-Long, merged into an existing summary")
    args = p.parse_args()
    if not args.extra_only:
        stats = {name: write_variant(name, args.replays, args.out) for name in VARIANTS}
        cam512 = {name: write_cam512(name, args.replays, args.out) for name in ("final", "settled", "agreed")}
    pools = {name: write_variant_pools(name, args.replays, args.out) for name in ("final", "settled", "agreed")}
    long_moves = {name or "submitted": write_long(name, args.replays, args.out) for name in [None, *VARIANTS]}
    if args.relabel_only:
        return 0
    long_res = analyse_long(args.out, args.processes)
    summary = json.loads(args.summary.read_text()) if args.extra_only and args.summary.exists() else {}
    if not args.extra_only:
        res = analyse(args.out, args.processes)
        summary |= {"label_moves": stats, "label_moves_cam512": cam512, "variants": res}
    summary |= {"label_moves_variant_pools": pools, "label_moves_long": long_moves, "long": long_res}
    args.summary.write_text(json.dumps(summary, indent=1))
    if not args.extra_only:
        report(res, stats)
    print("\nVariant-pool label moves (7b_binary's rows)")
    for name, by in pools.items():
        for key, st in by.items():
            print(f"  {name:15}{key:16}" + "  ".join(f"{k}={v}" for k, v in sorted(st.items())))
    report_long(long_res, long_moves)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
