#!/usr/bin/env python3
"""Is near-miss discrimination a property of the judge or of the task?

The project began by treating near-miss discrimination as a judge attribute:
some reward models have it, some do not, and the paper's job is to measure which.
Three results pushed against that reading before this one.

  * The H3 ladder was collinear. Across 33 judges spanning scale, prompting,
    input budget, resolution, cropping and goal conditioning, near-miss and
    gross-failure AUROC ranked almost identically. Judges barely differ.
  * Qwen3-VL-8B showed no near-miss penalty on libero_spatial and a large one on
    libero_object. Same judge, opposite conclusion.
  * libero_goal produced small asymmetries where libero_object produced huge
    ones, for the same judges on the same day.

This decomposes the variance directly. For every (task, judge) cell with enough
near-miss failures to estimate an AUROC, it computes a two-way decomposition and
reports how much of the spread is attributable to which task is being scored
versus which judge is doing the scoring.

If task dominates, then "can VLM judges detect near-misses?" is the wrong
question, and a benchmark reporting one aggregate number over a fixed task set is
characterising its task set at least as much as its models.

Complete cells only. An unbalanced grid would confound the two effects with
which judges happen to have been run on which tasks, and the whole point is to
separate them.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

from nearmiss import metrics  # noqa: E402
from nearmiss.config import (  # noqa: E402
    DEFAULT_JUDGES, DEFAULT_SUITES, FUNCTIONAL_MIN, NEAR_MAX_MULT, NON_QWEN, QWEN_ONLY,
)

MIN_NEAR = 8  # below this a per-task AUROC is noise rather than an estimate


def near_auroc(rows) -> float | None:
    """Success-vs-near-miss AUROC over one (task, judge) cell."""
    S = {(r["task_id"], r["demo"]): r for r in rows if r["condition"] == "S"}
    near = [r for r in rows
            if r["condition"] == "F"
            and r.get("boundary_multiple", 9) <= NEAR_MAX_MULT
            and (r["task_id"], r["demo"]) in S]
    if len(near) < MIN_NEAR:
        return None
    s = np.array([S[(r["task_id"], r["demo"])]["score"] for r in near])
    f = np.array([r["score"] for r in near])
    return float(metrics.auroc(s, f))


def overall_auroc(suites, judge) -> float:
    """Success vs *all* failures, pooled over suites. The functionality screen."""
    vals = []
    for _, d in suites:
        path = ROOT / d / f"scores_{judge}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text())
        S = {(r["task_id"], r["demo"]): r for r in rows if r["condition"] == "S"}
        F = [r for r in rows if r["condition"] == "F" and (r["task_id"], r["demo"]) in S]
        if not F:
            continue
        vals.append(metrics.auroc(
            np.array([S[(r["task_id"], r["demo"])]["score"] for r in F]),
            np.array([r["score"] for r in F])))
    return float(np.mean(vals)) if vals else float("nan")


def build_grid(suites, judges):
    """(cells, task_names). cells maps (suite, task_id, judge) -> AUROC."""
    cells, names = {}, {}
    for suite, d in suites:
        for judge in judges:
            path = ROOT / d / f"scores_{judge}.json"
            if not path.exists():
                continue
            by_task = collections.defaultdict(list)
            for r in json.loads(path.read_text()):
                by_task[r["task_id"]].append(r)
                names[(suite, r["task_id"])] = r["task"]
            for tid, rows in by_task.items():
                a = near_auroc(rows)
                if a is not None:
                    cells[(suite, tid, judge)] = a
    return cells, names


def decompose(cells, judges):
    """Two-way variance decomposition over the complete (task x judge) grid."""
    tasks = sorted({(s, t) for s, t, _ in cells})
    js = [j for j in judges if any(k[2] == j for k in cells)]
    M = np.full((len(tasks), len(js)), np.nan)
    for (s, t, j), a in cells.items():
        if j in js:
            M[tasks.index((s, t)), js.index(j)] = a
    keep = ~np.isnan(M).any(axis=1)
    dropped = [t for t, k in zip(tasks, keep) if not k]
    M, tasks = M[keep], [t for t, k in zip(tasks, keep) if k]
    if M.shape[0] < 3:
        raise SystemExit(f"only {M.shape[0]} complete tasks — not enough to decompose")

    grand = M.mean()
    task_means, judge_means = M.mean(axis=1), M.mean(axis=0)
    ss_task = M.shape[1] * ((task_means - grand) ** 2).sum()
    ss_judge = M.shape[0] * ((judge_means - grand) ** 2).sum()
    ss_tot = ((M - grand) ** 2).sum()
    return {
        "n_tasks": M.shape[0], "n_judges": M.shape[1], "dropped_tasks": dropped,
        "grand_mean": float(grand),
        "task_means": {f"{s}:{t}": float(m) for (s, t), m in zip(tasks, task_means)},
        "judge_means": {j: float(m) for j, m in zip(js, judge_means)},
        "task_sd": float(task_means.std()), "judge_sd": float(judge_means.std()),
        "var_task": float(ss_task / ss_tot), "var_judge": float(ss_judge / ss_tot),
        "var_residual": float((ss_tot - ss_task - ss_judge) / ss_tot),
        "_cells": {f"{s}:{t}": list(row) for (s, t), row in zip(tasks, M)},
        "task_to_judge_ratio": float(ss_task / ss_judge) if ss_judge > 0 else float("inf"),
    }


# Subsets to report the decomposition over. The ratio is not one number and
# should not be quoted as one: it depends on which tasks are in the set, which is
# the paper's own thesis applied to the paper's own statistic.
#
# The headline is the SINGLE-STAGE subset, deliberately the most conservative.
# Adding libero_10 raises the ratio from ~10x to ~70x, but every judge is at
# chance there, so judge variance is compressed by a floor effect and the ratio
# is inflated by it. Quoting the larger number would be overclaiming.
SUBSETS = {
    "single-stage (headline)": ["libero_spatial", "libero_object", "libero_goal"],
    "+ long-horizon": ["libero_spatial", "libero_object", "libero_goal", "libero_10"],
    "+ structural failures": ["libero_spatial", "libero_object", "libero_goal",
                              "libero_10", "libero_10_trunc"],
}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results" / "task_variance")
    args = p.parse_args()

    # Judge-pool sensitivity, reported first because it is the more dangerous of
    # the two. Restricting the pool to one model family understates judge
    # variance by construction, and the first version of this analysis did
    # exactly that -- an all-Qwen pool gave 10x, and adding two other families
    # took it to 1.5x.
    sub = [(s, d) for s, d in DEFAULT_SUITES
           if s in SUBSETS["single-stage (headline)"] and (ROOT / d).exists()]
    func = {j: overall_auroc(sub, j) for j in DEFAULT_JUDGES}
    working = [j for j, a in func.items() if a >= FUNCTIONAL_MIN]
    print("judge functionality screen (success vs all failures, pooled):")
    for j, a in func.items():
        flag = "" if a >= FUNCTIONAL_MIN else "   <- at chance, excluded below"
        print(f"  {j:<22} {a:.3f}{flag}")

    print("\nsensitivity to judge pool:")
    pools = [("Qwen-derived only", QWEN_ONLY), ("all judges tested", DEFAULT_JUDGES),
             (f"functional only", working)]
    for jlabel, jpool in pools:
        c, _ = build_grid(sub, jpool)
        try:
            r = decompose(c, jpool)
        except SystemExit:
            continue
        print(f"  {jlabel:<22} {r['n_judges']} judges   task {r['var_task']:>4.0%}   "
              f"judge {r['var_judge']:>4.0%}   ratio {r['task_to_judge_ratio']:>5.1f}x")
    functional = None
    if len(working) >= 2:
        c, _ = build_grid(sub, working)
        functional = {**decompose(c, working), "judges": working,
                      "screen": {j: func[j] for j in DEFAULT_JUDGES},
                      "functional_min": FUNCTIONAL_MIN}
    non_qwen_working = [j for j in working if j not in QWEN_ONLY]
    if non_qwen_working:
        print(f"\n  functional non-Qwen judges: {non_qwen_working} -- the confound "
              "between\n  'functional' and 'Qwen-derived' is broken, so the ratio below "
              "is not\n  a within-family result.")
    if not non_qwen_working:
        print("\n  CONFOUND: every functional judge is Qwen-derived, and both non-Qwen")
        print("  judges tested are at chance. 'Functional' and 'Qwen-derived' are")
        print("  therefore perfectly confounded in this pool, so the 10x figure cannot")
        print("  distinguish 'task dominates among working judges' from 'task dominates")
        print("  within one model family'. Breaking it needs a functional non-Qwen judge.")
    print()

    print("sensitivity to task set (the ratio is not a single number):")
    sens = {}
    for label, names in SUBSETS.items():
        sub = [(s, d) for s, d in DEFAULT_SUITES if s in names and (ROOT / d).exists()]
        if len(sub) < 2:
            continue
        c, _ = build_grid(sub, DEFAULT_JUDGES)
        try:
            r = decompose(c, DEFAULT_JUDGES)
        except SystemExit:
            continue
        sens[label] = {k: r[k] for k in
                       ("n_tasks", "var_task", "var_judge", "task_to_judge_ratio")}
        print(f"  {label:<26} {r['n_tasks']:>3} tasks   task {r['var_task']:>4.0%}   "
              f"judge {r['var_judge']:>4.0%}   ratio {r['task_to_judge_ratio']:>6.1f}x")
    print()

    headline = SUBSETS["single-stage (headline)"]
    suites = [(s, d) for s, d in DEFAULT_SUITES
              if s in headline and (ROOT / d).exists()]
    cells, names = build_grid(suites, DEFAULT_JUDGES)
    if not cells:
        raise SystemExit("no scored suites found")
    res = decompose(cells, DEFAULT_JUDGES)

    print(f"complete grid: {res['n_tasks']} tasks x {res['n_judges']} judges "
          f"over {len(suites)} suites")
    if res["dropped_tasks"]:
        print(f"  dropped {len(res['dropped_tasks'])} incomplete task(s): "
              f"{res['dropped_tasks']}")
    print(f"\nnear-miss AUROC, grand mean {res['grand_mean']:.3f}")
    tm, jm = res["task_means"], res["judge_means"]
    print(f"  across TASKS  {min(tm.values()):.3f} to {max(tm.values()):.3f}"
          f"   (sd {res['task_sd']:.3f})")
    print(f"  across JUDGES {min(jm.values()):.3f} to {max(jm.values()):.3f}"
          f"   (sd {res['judge_sd']:.3f})")
    print(f"\nvariance explained:  task {res['var_task']:.0%}   "
          f"judge {res['var_judge']:.0%}   residual {res['var_residual']:.0%}")
    print(f"task-to-judge variance ratio: {res['task_to_judge_ratio']:.1f}x")

    ranked = sorted(tm.items(), key=lambda kv: kv[1])
    print("\nhardest:")
    for k, v in ranked[:4]:
        s, t = k.split(":")
        print(f"  {v:.3f}  [{s}] {names[(s, int(t))][:58]}")
    print("easiest:")
    for k, v in ranked[-4:]:
        s, t = k.split(":")
        print(f"  {v:.3f}  [{s}] {names[(s, int(t))][:58]}")

    args.out.mkdir(parents=True, exist_ok=True)
    plot(res, names, args.out / "task_variance.png")
    (args.out / "task_variance.json").write_text(json.dumps(
        {**res, "sensitivity": sens, "functional": functional,
         "task_names": {f"{s}:{t}": n for (s, t), n in names.items()}}, indent=2))
    return 0


def plot(res, names, path):
    """Every judge on every task, ordered by task difficulty.

    The figure has to make one comparison visually obvious: the vertical spread
    within a task (judges) against the horizontal spread across tasks. Anything
    that reports a single aggregate is collapsing the larger of the two.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    tm = res["task_means"]
    order = sorted(tm, key=lambda k: tm[k])
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=160)
    for i, key in enumerate(order):
        vals = res.get("_cells", {}).get(key)
        if vals:
            ax.scatter([i] * len(vals), vals, s=16, color="#1f4e79", alpha=0.55, zorder=2)
        ax.scatter([i], [tm[key]], s=70, marker="_", color="#c62828", zorder=3)
    ax.axhline(0.5, ls=":", color="#888", lw=1)
    ax.text(len(order) - 0.5, 0.505, "chance", fontsize=7, color="#888", ha="right")
    ax.axhline(res["grand_mean"], ls="--", color="#c62828", lw=1, alpha=0.5)
    ax.text(0, res["grand_mean"] + 0.008, "what an aggregate benchmark reports",
            fontsize=7.5, color="#c62828")
    labels = [names.get((k.split(":")[0], int(k.split(":")[1])), k) for k in order]
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([l[:34] for l in labels], rotation=38, ha="right", fontsize=6.5)
    ax.set_ylabel("near-miss AUROC")
    ax.set_title(f"Task explains {res['var_task']:.0%} of the variance, judge "
                 f"{res['var_judge']:.0%}\n(each dot is one of "
                 f"{res['n_judges']} judges; red dash is the task mean)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(path)
    print(f"figure -> {path}")


if __name__ == "__main__":
    raise SystemExit(main())
