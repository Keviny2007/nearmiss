#!/usr/bin/env python3
"""Does any pre-specified feature predict a task's near-miss difficulty?

If one does, §7 stops ending on an open question and the recommendation in §10
stops being "run our bisection on everything". A screening rule computable from
frames alone would make difficulty-stratified reporting cheap.

The features are fixed in scripts/analyze/task_features.py, which was written and
committed before any correlation here was computed. This file only correlates.

THE DISCIPLINE, because n is small and one hypothesis has already been spent.
The container-geometry hypothesis was tested on these same 14 tasks and refuted.
Testing six more predictors on the same points is a multiple-comparisons problem
with an obvious failure mode: something will correlate. So:

  * every pre-specified feature is reported, not the best one;
  * p-values carry a Holm correction across the family;
  * the 14 single-stage tasks are the discovery set and the long-horizon suites
    are held out, untouched, as validation. A predictor that survives on held-out
    tasks is worth putting in a paper; one that does not is a story about 14
    points.

Difficulty is the mean near-miss AUROC over the functional judges, so that a
single weak judge cannot define which tasks are hard.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

FEATURES = ["near_offset_cm", "pixel_delta_near", "pixel_delta_gross",
            "goal_area_frac", "object_area_frac", "offset_over_goal",
            "delta_ratio_near_gross"]
DISCOVERY = ("libero_spatial", "libero_object", "libero_goal")
HELDOUT = ("libero_10", "libero_10_trunc")


def _tv():
    spec = importlib.util.spec_from_file_location("tv", ROOT / "scripts" / "analyze" / "task_variance.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def spearman_p(x, y, n_perm=20000, seed=0):
    """Rank correlation with a permutation p-value.

    Permutation rather than a t-approximation because n is 14 and the features
    are not normal.
    """
    from nearmiss import metrics
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5:
        return float("nan"), float("nan"), len(x)
    r = metrics.spearman(x, y)
    rng = np.random.default_rng(seed)
    null = np.array([metrics.spearman(x, rng.permutation(y)) for _ in range(n_perm)])
    return float(r), float((np.abs(null) >= abs(r)).mean()), len(x)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, preserving input order."""
    idx = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(running, 1.0)
    return adj


def difficulty_by_task(tv, suites):
    """Mean near-miss AUROC over functional judges, per (suite, task)."""
    sub = [(s, d) for s, d in tv.DEFAULT_SUITES if s in suites and (ROOT / d).exists()]
    func = {j: tv.overall_auroc(sub, j) for j in tv.DEFAULT_JUDGES}
    working = [j for j, a in func.items() if a >= tv.FUNCTIONAL_MIN]
    cells, names = tv.build_grid(sub, working)
    out = {}
    for (suite, tid, _judge), val in cells.items():
        out.setdefault((suite, tid), []).append(val)
    return ({k: float(np.mean(v)) for k, v in out.items() if len(v) == len(working)},
            names, working)


def assemble(feats, diff, names, dedupe_by_task=False):
    """One row per (suite, task), or per task if `dedupe_by_task`.

    Deduplication matters for the held-out set. libero_10 and libero_10_trunc are
    the *same six tasks* under two failure families, so treating them as twelve
    independent points doubles the effective sample and inflates any p-value
    computed over them. The first run of this analysis did exactly that and
    produced a "significant" held-out predictor (object_area_frac, Holm p=0.002)
    whose discovery-set correlation was -0.070 -- opposite sign, on six real
    tasks counted twice.
    """
    rows = []
    for (suite, tid), y in diff.items():
        f = feats.get(suite, {}).get(str(tid))
        if not f:
            continue
        rows.append({"suite": suite, "task": names.get((suite, tid), ""),
                     "difficulty": y, **{k: f.get(k, np.nan) for k in FEATURES}})
    if not dedupe_by_task:
        return rows
    merged = {}
    for r in rows:
        merged.setdefault(r["task"], []).append(r)
    out = []
    for task, group in merged.items():
        avg = {"suite": "+".join(sorted({g["suite"] for g in group})), "task": task}
        for k in ["difficulty"] + FEATURES:
            vals = [g[k] for g in group if np.isfinite(g[k])]
            avg[k] = float(np.mean(vals)) if vals else np.nan
        out.append(avg)
    return out


def report(rows, label, seed=0):
    print(f"\n=== {label}: {len(rows)} tasks")
    if len(rows) < 5:
        print("   too few to correlate"); return {}
    y = [r["difficulty"] for r in rows]
    res, ps = {}, []
    for f in FEATURES:
        r, p, n = spearman_p([row[f] for row in rows], y, seed=seed)
        res[f] = {"rho": r, "p_raw": p, "n": n}
        ps.append(p if np.isfinite(p) else 1.0)
    adj = holm(np.array(ps))
    for f, a in zip(FEATURES, adj):
        res[f]["p_holm"] = float(a)
    print(f"   {'feature':<24}{'rho':>8}{'p':>9}{'p(Holm)':>10}{'n':>5}")
    print("   " + "-" * 56)
    for f in sorted(FEATURES, key=lambda k: -abs(res[k]["rho"] if np.isfinite(res[k]["rho"]) else 0)):
        v = res[f]
        star = "  *" if v["p_holm"] < 0.05 else ""
        print(f"   {f:<24}{v['rho']:>8.3f}{v['p_raw']:>9.4f}{v['p_holm']:>10.4f}{v['n']:>5}{star}")
    return res


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, default=ROOT / "results" / "task_features.json")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "difficulty_prediction.json")
    args = p.parse_args()
    if not args.features.exists():
        raise SystemExit(f"{args.features} missing — run scripts/analyze/task_features.py where the frames are")

    feats = json.loads(args.features.read_text())
    tv = _tv()
    diff_d, names_d, working = difficulty_by_task(tv, DISCOVERY)
    diff_h, names_h, _ = difficulty_by_task(tv, HELDOUT)
    print(f"difficulty = mean near-miss AUROC over {len(working)} functional judges: {working}")

    disc = assemble(feats, diff_d, names_d)
    # Averaged across failure families so each held-out task counts once.
    held = assemble(feats, diff_h, names_h, dedupe_by_task=True)
    r_disc = report(disc, "DISCOVERY (single-stage)")
    r_held = report(held, "HELD OUT (long-horizon)")

    survivors = [f for f in FEATURES
                 if r_disc.get(f, {}).get("p_holm", 1) < 0.05
                 and np.isfinite(r_held.get(f, {}).get("rho", np.nan))
                 and np.sign(r_held[f]["rho"]) == np.sign(r_disc[f]["rho"])
                 and abs(r_held[f]["rho"]) > 0.3]
    print()
    if survivors:
        print(f"SURVIVES discovery + held-out with consistent sign: {survivors}")
        print("  -> a screening rule is available; §7 can state it and §10 can use it.")
    else:
        sig = [f for f in FEATURES if r_disc.get(f, {}).get("p_holm", 1) < 0.05]
        print(f"NO predictor survives. Significant in discovery after Holm: {sig or 'none'}")
        print("  -> §7 keeps the open question, and it is now an open question with a")
        print("     pre-specified, corrected, held-out search behind it rather than an")
        print("     absence of effort.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"discovery": r_disc, "held_out": r_held, "survivors": survivors,
         "judges": working, "n_discovery": len(disc), "n_heldout": len(held),
         "rows": disc + held}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
