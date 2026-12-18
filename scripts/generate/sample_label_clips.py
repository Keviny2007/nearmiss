#!/usr/bin/env python
"""Pick the clips for the human labelling study and write its blind materials.

Reviewer 6T2i asks which near-misses are visible failures and what a human
ceiling would be. People rate the same clips the judges scored, so every human
number has a judge number on identical rollouts. See labeling/PROTOCOL.md.

Clips carry the labels of results/relabeled/agreed (scripts/analyze/final_labels.py):
only rollouts on which the predicate reads the same at the last step and a second
later, so a clip's label doesn't depend on which reading the paper settles on. A clip
can still end with an object in the air, so long as it doesn't then land in the goal.

An instance is used only if it has an untouched success, a success pushed to about
0.75x its boundary, a near failure and a gross failure. It gets those four clips in
each of two views, half of them successes: the judges' own 8 frames, and a 512-pixel
video replay of the same rollout. Nobody sees one instance in both views.

Writes:
  results/human_labels/design.json    the key: what every clip is. Raters never see it.
  results/human_labels/manifest.json  the blind materials the page reads.
  <site>/manifest.js                  the same, loadable from disk or a host.

Nothing here touches a simulator. Run scripts/generate/export_label_clips.py and
scripts/generate/render_label_videos.py on the cluster afterwards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from nearmiss.config import GROSS_MIN_MULT, NEAR_MAX_MULT
from nearmiss.scoring.base import PROMPTS, TOLERANCE_SENTENCE

ROOT = Path(__file__).resolve().parents[2]
SUITES = ("spatial", "object", "goal")
LABELS = "agreed"  # results/relabeled/<LABELS>
# Spatial and Object keep 25 usable instances to hold a rater to about an hour. Goal
# uses all it has.
N_INSTANCES = {"spatial": 25, "object": 25, "goal": 21}
NEAR = (1.0, NEAR_MAX_MULT)
GROSS = (GROSS_MIN_MULT, float("inf"))
PUSHED_OK = 0.75
PUSHED = (0.65, 0.85)  # a relabelled instance's rungs no longer sit at exact multiples
BANDS = ("S", "P_ok", "near", "gross")
N_FRAMES = 8  # what the VLM judges receive; see LadderVariant.n_frames
MIN_INSTANCE_GAP = 6  # trials between two clips of one instance
MIN_REPEAT_GAP = 30  # trials between a clip and its repeat
REPEATS_PER_SUITE = 2  # per block
N_RATER_CODES = 24
JUDGE_FILE = "scores_7b_binary.json"  # any judge: only the row metadata is used here
SCALE = ("Definitely not", "Probably not", "Probably yes", "Definitely yes")
QUESTION = PROMPTS["binary"].split("\n")[2]
VERSION = 3  # the page discards saved answers from any other version
STAND_IN_M = 0.005  # a separate render ending this close to a rollout counts as ending the same way


def digest(*parts) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:12]


def load_rows(path: Path) -> dict:
    """{(task_id, demo): {rung: row}}, where a rung is the multiple the rollout was generated at."""
    rows = json.loads(path.read_text())
    out: dict = defaultdict(dict)
    for r in rows:
        out[(r["task_id"], r["demo"])][float(r["stored_multiple"])] = r
    return out


def rungs_in(rows: dict, condition: str, band: tuple[float, float]) -> list[float]:
    """Rungs of one instance with this label whose multiple, after relabelling, falls in the band."""
    return sorted(m for m, r in rows.items()
                  if r["condition"] == condition and band[0] <= r["boundary_multiple"] <= band[1])


def usable(rows: dict):
    """(pushed rung, near rungs, gross rungs) of one instance, or None if it lacks a clip type."""
    if 0.0 not in rows:
        return None
    pushed, near, gross = rungs_in(rows, "P_ok", PUSHED), rungs_in(rows, "F", NEAR), rungs_in(rows, "F", GROSS)
    if not (pushed and near and gross):
        return None
    return min(pushed, key=lambda m: abs(rows[m]["boundary_multiple"] - PUSHED_OK)), near, gross


def stands_in(a: dict, b: dict) -> bool:
    """Did these two renders of a rollout end the same way? Same check as scripts/analyze/human_labels.py."""
    if (a["condition"] == "F") != (b["condition"] == "F"):
        return False
    x, y = a.get("target_offset_m"), b.get("target_offset_m")
    return x is None or y is None or abs(x - y) < STAND_IN_M


def usable_at_512(rows: dict, other: dict | None):
    """As `usable`, on the rungs where the 512-pixel judges scored a rollout that ended the same way."""
    if not other:
        return None
    return usable({m: r for m, r in rows.items() if m in other and stands_in(r, other[m])})


def corrected_tolerance(rows: list[dict], cm_step: float = 0.5) -> dict[str, float]:
    """{task: cm}, midway between where its pushed successes end and where its failures begin."""
    by_task = defaultdict(lambda: {"P_ok": [], "F": []})
    for r in rows:
        if r["condition"] in ("P_ok", "F") and r.get("target_offset_m") is not None:
            by_task[r["task"]][r["condition"]].append(100 * r["target_offset_m"])
    out = {}
    for task, off in by_task.items():
        if off["P_ok"] and off["F"]:
            mid = (np.percentile(off["P_ok"], 95) + np.percentile(off["F"], 5)) / 2
            out[task] = float(round(mid / cm_step) * cm_step)
    return out


def choose_instances(candidates: dict, n: int, rng: random.Random, prefer: set | frozenset = frozenset()) -> list:
    """Spread `n` instances evenly across tasks, within a task taking those in `prefer` first.

    `candidates` is {(task, demo): ...}.
    """
    by_task = defaultdict(list)
    for k in sorted(candidates):
        by_task[k[0]].append(k)
    for demos in by_task.values():
        rng.shuffle(demos)
        demos.sort(key=lambda k: k in prefer)  # stable; the last are taken first
    tasks = sorted(by_task)
    rng.shuffle(tasks)
    out = []
    while len(out) < n and any(by_task.values()):
        for t in tasks:
            if by_task[t] and len(out) < n:
                out.append(by_task[t].pop())
    return sorted(out)


def assign_rungs(chosen: list, candidates: dict, rng: random.Random) -> dict:
    """Balance which near and gross rung each instance contributes, across the suite."""
    order = chosen[:]
    rng.shuffle(order)
    used = {"near": Counter(), "gross": Counter()}
    out = {}
    for k in order:
        _, near, gross = candidates[k]
        n = min(near, key=lambda m: (used["near"][m], rng.random()))
        g = min(gross, key=lambda m: (used["gross"][m], rng.random()))
        used["near"][n] += 1
        used["gross"][g] += 1
        out[k] = (n, g)
    return out


def split_sets(chosen: list, rng: random.Random) -> dict:
    """Split instances into sets X and Y, balanced within suite and within task."""
    by_task = defaultdict(list)
    for k in chosen:
        by_task[k[0]].append(k)
    out, i = {}, rng.randrange(2)
    for t in sorted(by_task):
        demos = by_task[t]
        rng.shuffle(demos)
        for k in demos:
            out[k] = "XY"[i % 2]
            i += 1
    return out


def spaced_order(ids: list, key: dict, gap: int, rng: random.Random, tries: int = 500) -> list:
    """Random order in which clips sharing a key sit more than `gap` trials apart."""
    for _ in range(tries):
        pool = ids[:]
        rng.shuffle(pool)
        out: list = []
        last: dict = {}
        while pool:
            for i, c in enumerate(pool):
                if len(out) - last.get(key[c], -10**9) > gap:
                    last[key[c]] = len(out)
                    out.append(pool.pop(i))
                    break
            else:
                break
        if not pool:
            return out
    raise RuntimeError("could not space the clips; lower the gap")


def insert_repeats(order: list, repeats: list, key: dict, rng: random.Random,
                   repeat_gap: int = MIN_REPEAT_GAP, instance_gap: int = MIN_INSTANCE_GAP) -> list:
    """Add a second showing of each repeat, well after the first and clear of its instance."""
    out = order[:]
    for r in repeats:
        first = out.index(r)
        slots = list(range(first + repeat_gap + 1, len(out) + 1))
        rng.shuffle(slots)
        for s in slots:
            near = out[max(0, s - instance_gap): s + instance_gap]
            if all(key[c] != key[r] for c in near):
                out.insert(s, r)
                break
        else:
            raise RuntimeError(f"no slot for repeat {r}")
    return out


def block_order(ids: list, repeats: list, key: dict, rng: random.Random, tries: int = 500) -> list:
    """One rater's order for one block. A repeat first shown near the end has no slot, so redraw."""
    for _ in range(tries):
        try:
            return insert_repeats(spaced_order(ids, key, MIN_INSTANCE_GAP, rng), repeats, key, rng)
        except RuntimeError:
            continue
    raise RuntimeError("could not place the repeats")


def build(args) -> tuple[dict, dict]:
    rng = random.Random(args.seed)
    salt = f"nearmiss-labels-{args.seed}"
    clips, sheets, instances, practice_pool, tolerance = {}, {}, [], [], {}

    for suite in SUITES:
        same = load_rows(args.results / "relabeled" / LABELS / suite / JUDGE_FILE)
        render = load_rows(args.results / "relabeled" / f"{LABELS}_cam512" / suite / JUDGE_FILE)
        tolerance.update(corrected_tolerance([r for rows in same.values() for r in rows.values()]))
        candidates = {k: u for k in same if (u := usable(same[k]))}
        # The judges at 512 pixels scored only some demos, in renders of their own. Where they
        # scored a rollout that ended the same way, use it, so that people can be compared with them.
        at_512 = {k: u for k in candidates if (u := usable_at_512(same[k], render.get(k)))}
        candidates.update(at_512)
        chosen = choose_instances(candidates, N_INSTANCES[suite], rng, prefer=set(at_512))
        rungs = assign_rungs(chosen, candidates, rng)
        sets = split_sets(chosen, rng)
        for k in chosen:
            task_id, demo = k
            near_m, gross_m = rungs[k]
            wanted = {"S": 0.0, "P_ok": candidates[k][0], "near": near_m, "gross": gross_m}
            task = same[k][0.0]["task"]
            instances.append({"suite": suite, "task_id": task_id, "task": task, "demo": demo, "set": sets[k],
                              "pushed_rung": candidates[k][0], "near_rung": near_m, "gross_rung": gross_m,
                              "scored_at_512": k in at_512})
            # Part 1's frames come from one image sheet per instance, its rows in random order.
            sheet = digest(salt, suite, task_id, demo, "same")
            rows = list(BANDS)
            rng.shuffle(rows)
            sheets[sheet] = {"suite": suite, "view": "same",
                             "rows": [same[k][wanted[b]]["traj_id"] for b in rows],
                             "success": [same[k][wanted[b]]["condition"] != "F" for b in rows],
                             "stored_success": [same[k][wanted[b]]["stored_condition"] != "F" for b in rows]}
            for view in ("same", "best"):
                for row, band in enumerate(rows):
                    r = same[k][wanted[band]]
                    # The rollout is part of the id, so a re-pick can never reuse a stale video.
                    cid = digest(salt, suite, task_id, demo, view, band, r["traj_id"])
                    tol = (TOLERANCE_SENTENCE.format(cm=tolerance[task])
                           if view == "best" and task in tolerance else "")
                    clips[cid] = {"suite": suite, "task_id": task_id, "task": task, "demo": demo, "view": view,
                                  "band": band, "condition": r["condition"], "multiple": r["boundary_multiple"],
                                  "rung": wanted[band], "traj_id": r["traj_id"], "offset_m": r.get("target_offset_m"),
                                  "set": sets[k], "sheet": sheet if view == "same" else None,
                                  "row": row if view == "same" else None, "rows": 4 if view == "same" else None,
                                  "tolerance": tol}
        # Practice clips come from instances outside the study.
        outside = sorted(k for k in same if k not in chosen and 0.0 in same[k]
                         and rungs_in(same[k], "F", NEAR) and rungs_in(same[k], "F", GROSS))
        practice_pool.append((suite, same, outside))

    # Practice: two clips per suite, one success and one failure, no feedback, never analysed.
    practice = []
    for suite, same, outside in practice_pool:
        for k, cond in zip(rng.sample(outside, 2), ("S", "F")):
            rung = 0.0 if cond == "S" else rng.choice(rungs_in(same[k], "F", NEAR) + rungs_in(same[k], "F", GROSS))
            r = same[k][rung]
            sheet = digest(salt, "practice", suite, r["traj_id"])
            sheets[sheet] = {"suite": suite, "view": "same", "rows": [r["traj_id"]], "success": [cond != "F"],
                             "stored_success": [r["stored_condition"] != "F"]}
            cid = digest(salt, sheet, "practice")
            clips[cid] = {"suite": suite, "task_id": k[0], "task": r["task"], "demo": k[1], "view": "same",
                          "band": "practice", "condition": cond, "multiple": r["boundary_multiple"], "rung": rung,
                          "traj_id": r["traj_id"], "offset_m": r.get("target_offset_m"), "set": None, "sheet": sheet,
                          "row": 0, "rows": 1, "tolerance": ""}
            practice.append(cid)
    rng.shuffle(practice)

    # Group A sees set X at the judges' input and set Y at the better view; group B the reverse.
    # Nobody sees one instance in both views.
    def block(set_name: str, view: str) -> list:
        return sorted(c for c, v in clips.items() if v["set"] == set_name and v["view"] == view)

    groups = {"A": {"block1": block("X", "same"), "block2": block("Y", "best")},
              "B": {"block1": block("Y", "same"), "block2": block("X", "best")}}
    key = {c: (v["suite"], v["task_id"], v["demo"]) for c, v in clips.items()}

    for g in groups.values():
        for b in ("block1", "block2"):
            picks, cycle = [], 0
            for suite in SUITES:
                pool = [c for c in g[b] if clips[c]["suite"] == suite]
                rng.shuffle(pool)
                taken = []
                for _ in range(REPEATS_PER_SUITE):
                    band = BANDS[cycle % len(BANDS)]
                    cycle += 1
                    c = next(c for c in pool if clips[c]["band"] == band and key[c] not in {key[t] for t in taken})
                    taken.append(c)
                picks += taken
            g[f"repeats_{b}"] = sorted(picks)

    raters = {}
    for i in range(1, N_RATER_CODES + 1):
        code, g = f"R{i:02d}", groups["A" if i % 2 else "B"]
        r = random.Random(digest(salt, "rater", code))
        raters[code] = {"practice": practice,
                        "block1": block_order(g["block1"], g["repeats_block1"], key, r),
                        "block2": block_order(g["block2"], g["repeats_block2"], key, r)}
    # A short run for trying the page and timing it. Its labels are never analysed.
    r = random.Random(digest(salt, "pilot"))
    raters["PILOT"] = {"practice": practice[:2], "block1": r.sample(groups["A"]["block1"], 10),
                       "block2": r.sample(groups["A"]["block2"], 10)}

    design = {"version": VERSION, "labels": LABELS, "seed": args.seed, "n_frames": N_FRAMES, "n_instances": N_INSTANCES,
              "near_band": NEAR, "gross_band": [GROSS[0], None], "pushed_band": PUSHED,
              "tolerance_cm": {t: tolerance[t] for t in sorted(tolerance)},
              "judge_file": JUDGE_FILE, "instances": instances, "clips": clips, "sheets": sheets,
              "groups": groups, "practice": practice,
              "rater_group": {c: ("A" if int(c[1:]) % 2 else "B") for c in raters if c != "PILOT"}}

    def blind(c: str, v: dict) -> dict:
        media = ({"video": f"videos/{c}.mp4"} if v["view"] == "best"
                 else {"sheet": v["sheet"], "row": v["row"], "rows": v["rows"]})
        return {"task": v["task"], "tol": v["tolerance"], **media}

    manifest = {"version": VERSION, "question": QUESTION, "scale": SCALE, "n_frames": N_FRAMES,
                "clips": {c: blind(c, v) for c, v in clips.items()}, "raters": raters}
    return design, manifest


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=20261108)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "human_labels")
    p.add_argument("--site", type=Path, default=ROOT / "data" / "labeling_site")
    args = p.parse_args()

    design, manifest = build(args)
    args.out.mkdir(parents=True, exist_ok=True)
    args.site.mkdir(parents=True, exist_ok=True)
    (args.out / "design.json").write_text(json.dumps(design, indent=1))
    (args.out / "manifest.json").write_text(json.dumps(manifest))
    (args.site / "manifest.js").write_text("window.MANIFEST = " + json.dumps(manifest) + ";\n")
    # labeling/index.html is written for the artifact host, which adds this skeleton itself.
    (args.site / "index.html").write_text(
        '<!doctype html><html><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"></head><body>'
        + (ROOT / "labeling" / "index.html").read_text() + "</body></html>\n")

    studied = [c for c in design["clips"].values() if c["band"] != "practice"]
    print("instances", Counter(i["suite"] for i in design["instances"]))
    print("tasks", {s: len({i["task_id"] for i in design["instances"] if i["suite"] == s}) for s in SUITES})
    print("sets", Counter((i["suite"], i["set"]) for i in design["instances"]))
    print("also scored at 512 pixels", Counter(i["suite"] for i in design["instances"] if i["scored_at_512"]))
    for band in ("P_ok", "near", "gross"):
        print(band, "rungs", sorted(Counter((c["suite"], c["rung"]) for c in studied
                                            if c["band"] == band and c["view"] == "same").items()))
    print("tolerance cm", design["tolerance_cm"])
    r = manifest["raters"]["R01"]
    print("trials per rater", {k: len(v) for k, v in r.items()}, "sheets", len(design["sheets"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
