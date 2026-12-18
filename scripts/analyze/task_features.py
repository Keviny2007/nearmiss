#!/usr/bin/env python3
"""Per-task features that might predict near-miss difficulty. Extraction only.

Runs where the trajectory frames live. Computes a *pre-specified* feature set and
writes it out; the correlations against difficulty are computed separately, in
scripts/analyze/predict_difficulty.py, so that this file can be written and committed
before any relationship has been looked at.

WHY THESE FEATURES. H2 concludes judges score visual displacement rather than
predicate satisfaction. If that is right it makes a prediction at the task level:
tasks whose near-misses barely change the image should be the hard ones,
regardless of how many centimetres the object moved. Feature (2) below is that
prediction stated so it can fail. The rest are the obvious alternatives, included
so the analysis reports a set rather than a winner.

PRE-SPECIFIED FEATURES, committed before any correlation was computed:

  1. near_offset_cm     median object-to-goal distance in the near band. The
                        naive predictor: bigger miss, easier to see. Already
                        known to be wrong in the naive direction -- libero_object
                        near-misses are 9.2 cm and harder than libero_spatial's
                        3.1 cm -- so this is a negative control as much as a
                        candidate.
  2. pixel_delta_near   mean absolute pixel difference between the success's
                        final frame and each near-miss final frame, same
                        instance. Model-free. This is H2's prediction.
  3. pixel_delta_gross  the same for the gross band. Included so (2) can be
                        expressed as a ratio, separating "this task is visually
                        subtle everywhere" from "near-misses specifically are
                        subtle here".
  4. goal_area_frac     goal-region area as a fraction of the frame, from the
                        elimination mask already used for crop rungs. Cheap: it
                        needs frames only, no simulator and no bisection, so if
                        it predicts, the screening recommendation in the paper
                        becomes free.
  5. object_area_frac   apparent size of the manipulated object, same source.
  6. offset_over_goal   (1) divided by the goal region's linear extent. A 9 cm
                        miss of a basket and a 3 cm miss of a plate may be the
                        same miss in units that matter.

No other feature is added later without saying so. With 14 single-stage tasks
this is already more predictors than the sample supports, which is why
predict_difficulty.py reports all of them, corrects for multiplicity, and holds
out the long-horizon suites as validation.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

from nearmiss.config import GROSS_MIN_MULT, NEAR_MAX_MULT  # noqa: E402
from nearmiss.crop import change_mask, goal_mask  # noqa: E402

SUITES = [
    ("libero_spatial", "data/scripted/libero_spatial"),
    ("libero_object", "data/scripted/libero_object"),
    ("libero_goal", "data/scripted/libero_goal"),
    ("libero_10", "data/scripted/libero_10"),
    ("libero_10_trunc", "data/scripted/libero_10_trunc"),
]


def final(frames):
    return frames[-1].astype(np.int32)


def suite_features(root: Path) -> dict:
    index = json.loads((root / "index.json").read_text())
    by_inst = collections.defaultdict(list)
    for r in index:
        by_inst[(r["task_id"], r["demo"])].append(r)

    per_task = collections.defaultdict(lambda: collections.defaultdict(list))
    for (task_id, _demo), recs in by_inst.items():
        s = next((x for x in recs if x["condition"] == "S"), None)
        if s is None:
            continue
        try:
            sf = np.load(root / f"{s['traj_id']}.npz")["frames"]
        except Exception:
            continue

        # Goal and object regions, from frames alone (no simulator).
        sibs = []
        for x in recs:
            if x["traj_id"] == s["traj_id"]:
                continue
            try:
                f = np.load(root / f"{x['traj_id']}.npz")["frames"]
            except Exception:
                continue
            if len(f) >= 2:
                sibs.append((f[0], f[-1]))
        gm = goal_mask((sf[0], sf[-1]), sibs)
        cm = change_mask(sf[0], sf[-1])
        npix = gm.size
        per_task[task_id]["goal_area_frac"].append(gm.sum() / npix)
        per_task[task_id]["object_area_frac"].append(cm.sum() / npix)
        ys, xs = np.nonzero(gm)
        # np.ptp(...), not ys.ptp() -- the ndarray method was removed in numpy 2.
        extent = float(max(np.ptp(ys), np.ptp(xs))) if len(ys) else float("nan")
        per_task[task_id]["_goal_extent_px"].append(extent)

        s_final = final(sf)
        for x in recs:
            if x["condition"] != "F":
                continue
            mult = x.get("boundary_multiple", 0.0)
            band = ("near" if mult <= NEAR_MAX_MULT
                    else "gross" if mult >= GROSS_MIN_MULT else None)
            if band is None:
                continue
            try:
                ff = np.load(root / f"{x['traj_id']}.npz")["frames"]
            except Exception:
                continue
            d = float(np.abs(final(ff) - s_final).mean())
            per_task[task_id][f"pixel_delta_{band}"].append(d)
            if band == "near" and x.get("target_offset_m") is not None:
                per_task[task_id]["near_offset_cm"].append(x["target_offset_m"] * 100)

    out = {}
    for task_id, feats in per_task.items():
        row = {k: float(np.nanmedian(v)) for k, v in feats.items() if v and not k.startswith("_")}
        ext = feats.get("_goal_extent_px")
        if ext and row.get("near_offset_cm") is not None:
            row["offset_over_goal"] = row["near_offset_cm"] / float(np.nanmedian(ext))
        if row.get("pixel_delta_gross"):
            row["delta_ratio_near_gross"] = row.get("pixel_delta_near", np.nan) / row["pixel_delta_gross"]
        row["task"] = next(r["task"] for r in index if r["task_id"] == task_id)
        out[str(task_id)] = row
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results" / "task_features.json")
    args = p.parse_args()
    all_feats = {}
    for suite, d in SUITES:
        root = ROOT / d
        if not (root / "index.json").exists():
            print(f"skip {suite}: no index", flush=True)
            continue
        print(f"=== {suite}", flush=True)
        all_feats[suite] = suite_features(root)
        print(f"   {len(all_feats[suite])} tasks", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_feats, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
