#!/usr/bin/env python3
"""Score the natural-failure pool with the round-2 judge set (Amendment 4 §6).

Same judges, same readout, same caching discipline as the scripted round-2
sweeps — the rung definitions are imported from `score_ladder_scripted.py`
rather than redeclared, so the two arms cannot drift apart.

One deliberate difference, and its reason: goal images and goal-region windows
come from the **scripted** round-2 pool, not from the natural pool itself.

  * The judge definition requires a goal image from a successful episode of the
    same task from a *different* instance. Natural instances have exactly one
    trajectory each (one rollout per init state), so the natural pool cannot
    supply instance-matched goal masks at all, and its successes exist only
    where the policy happened to win.
  * The natural instances ARE the scripted instances — Amendment 4 §2 launches
    every rollout from the scripted arm's own init state — so the scripted
    pool's per-instance goal masks apply to the natural trajectories of the
    same (task, demo) scene, and its verified demo successes are exactly the
    "held-out successful demonstration" the frozen-encoder judges are defined
    against everywhere else in the project.

The own-instance exclusion is kept: a natural rollout of (task, demo) is never
scored against the scripted success of the same (task, demo), for the reason
recorded in Amendment 1's correction — successes and failures must not face
systematically different goal-image mismatch.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np


from nearmiss.crop import box_from_mask, goal_mask  # noqa: E402
from nearmiss.ladder import (  # noqa: E402
    anchor_ladder, crop_ladder, frame_budget_control, ladder, lineage_ladder,
    lineage_prompt_sweep,
)
from nearmiss.scoring.base import GOAL_CONDITIONED, warmup_cuda  # noqa: E402


# The round-2 judge set: every rung scored on the r2 scripted pools
# (results/ladder_10_r2), which is what the natural arm is compared against.
R2_JUDGES = [
    "roboreward8b", "roboreward8b_ours", "topreward_q3vl8", "q3vl8_binary",
    "7b_binary", "7b_rubric", "pixtral_rubric",
    "siglip_goal", "dinov2_crop50",
]

KEEP_KEYS = ("traj_id", "task_id", "task", "demo", "condition", "success",
             "progress_fraction", "progress_magnitude", "progress_excluded",
             "boundary", "boundary_multiple", "target_offset_m")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/natural/libero_10"))
    p.add_argument("--scripted", type=Path, default=Path("data/scripted/libero_10_r2"))
    p.add_argument("--out", type=Path, default=Path("results/natural_10"))
    p.add_argument("--only", nargs="*", default=None)
    args = p.parse_args()

    warmup_cuda()
    index = json.loads((args.data / "index.json").read_text())
    if not index:
        raise SystemExit("empty natural index")
    conds = sorted({r["condition"] for r in index})
    n_near = sum(1 for r in index
                 if r["condition"] == "F" and r.get("boundary_multiple") is not None
                 and r["boundary_multiple"] <= 1.35)
    print(f"natural index: {len(index)} rollouts, conditions {conds}, "
          f"{sum(1 for r in index if r['success'])} successes, "
          f"{n_near} bandable near failures", flush=True)
    # No abort on thin bands here: Amendment 4 §7's underpowered gate belongs to
    # the analysis, which reports the arm as failed rather than quietly not
    # existing. Scoring a small pool costs minutes.

    args.out.mkdir(parents=True, exist_ok=True)
    # The analysis runs locally and `pull` only syncs results/, so the index
    # (and the exclusion accounting inside it) travels with the scores.
    (args.out / "index.json").write_text(json.dumps(index, indent=1))
    # The geometric-family boundaries too: Amendment 4's secondary displacement
    # cut bands `target_offset_m` against the *terminal_offset* boundary of the
    # same instance, which lives only in the scripted index on the cluster.
    # units filter: the displacement cut bands metres against metres. A
    # truncation-family pool's boundaries are fractions and must not export.
    geo = [{"task_id": r["task_id"], "demo": r["demo"], "boundary": r["boundary"]}
           for r in json.loads((args.scripted / "index.json").read_text())
           if r.get("boundary") is not None and r.get("units") == "m"]
    seen, geo_unique = set(), []
    for g in geo:
        k = (g["task_id"], g["demo"])
        if k not in seen:
            seen.add(k)
            geo_unique.append(g)
    (args.out / "boundaries_geometric.json").write_text(json.dumps(geo_unique, indent=1))

    frames = {r["traj_id"]: np.load(args.data / f"{r['traj_id']}.npz")["frames"] for r in index}

    # --- goal images and goal-region windows, from the scripted r2 pool -------
    scripted = json.loads((args.scripted / "index.json").read_text())
    sframes = {r["traj_id"]: np.load(args.scripted / f"{r['traj_id']}.npz")["frames"]
               for r in scripted}

    succ_by_task: dict[int, list[tuple[str, tuple]]] = {}
    for r in scripted:
        if r["condition"] == "S":
            succ_by_task.setdefault(r["task_id"], []).append(
                (r["traj_id"], (r["task_id"], r["demo"]))
            )

    by_inst: dict[tuple, list[dict]] = {}
    for r in scripted:
        by_inst.setdefault((r["task_id"], r["demo"]), []).append(r)
    gmasks: dict[tuple, np.ndarray] = {}
    for inst, recs in by_inst.items():
        s = next((x for x in recs if x["condition"] == "S"), None)
        if s is None:
            continue
        sibs = [(sframes[x["traj_id"]][0], sframes[x["traj_id"]][-1])
                for x in recs if x["traj_id"] != s["traj_id"] and len(sframes[x["traj_id"]]) >= 2]
        sf = sframes[s["traj_id"]]
        gmasks[inst] = goal_mask((sf[0], sf[-1]), sibs)
    n_unmasked = sum(1 for r in index if (r["task_id"], r["demo"]) not in gmasks)
    print(f"goal masks from scripted pool: {len(gmasks)} instances "
          f"({n_unmasked} natural rollouts on unmasked instances)", flush=True)

    from nearmiss.scoring import build

    only = args.only if args.only is not None else R2_JUDGES
    rungs = [v for v in (ladder() + crop_ladder() + anchor_ladder()
                         + frame_budget_control() + lineage_ladder()
                         + lineage_prompt_sweep())
             if v.variant_id in only]
    missing = set(only) - {v.variant_id for v in rungs}
    if missing:
        raise SystemExit(f"unknown rung ids: {sorted(missing)}")

    for rung in rungs:
        out_path = args.out / f"scores_{rung.variant_id}.json"
        if out_path.exists():
            print(f"[{rung.variant_id}] cached, skipping", flush=True)
            continue
        print(f"\n=== {rung.variant_id} ({rung.backend}/{rung.model}) ===", flush=True)
        try:
            scorer = build(rung)
        except Exception as e:
            print(f"  RUNG UNAVAILABLE: {type(e).__name__}: {e}", flush=True)
            (args.out / f"FAILED_{rung.variant_id}.txt").write_text(f"{type(e).__name__}: {e}")
            continue
        try:
            t0, rows, skipped = time.time(), [], 0
            needs_goal = rung.backend == "embedding" or rung.prompt in GOAL_CONDITIONED
            for i, r in enumerate(index):
                kw = {}
                own = (r["task_id"], r["demo"])
                if needs_goal:
                    pool = [t for t, inst in succ_by_task.get(r["task_id"], []) if inst != own]
                    if not pool:
                        skipped += 1
                        continue
                    pick = zlib.crc32(r["traj_id"].encode()) % len(pool)
                    kw["goal_image"] = sframes[sorted(pool)[pick]][-1]
                if rung.crop_frac is not None:
                    if own not in gmasks:
                        skipped += 1
                        continue
                    kw["crop_box"] = box_from_mask(gmasks[own], rung.crop_frac)
                score, raw = scorer.score_episode(frames[r["traj_id"]], r["task"], **kw)
                rows.append({**{k: r.get(k) for k in KEEP_KEYS}, "score": float(score)})
                if (i + 1) % 50 == 0:
                    print(f"  {i+1}/{len(index)} ({time.time()-t0:.0f}s)", flush=True)
            if not rows:
                raise SystemExit(f"{rung.variant_id} produced no rows ({skipped} skipped)")
            out_path.write_text(json.dumps(rows))
            print(f"  done in {time.time()-t0:.0f}s, {len(rows)} rows"
                  f"{f', {skipped} skipped' if skipped else ''} -> {out_path}", flush=True)
        except (KeyError, TypeError, AttributeError, NameError, IndexError):
            raise  # our bug — fail the run, don't skip seventeen times
        except Exception as e:
            print(f"  RUNG FAILED: {type(e).__name__}: {e}", flush=True)
            (args.out / f"FAILED_{rung.variant_id}.txt").write_text(f"{type(e).__name__}: {e}")

    print("\nNATURAL SCORING COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
