#!/usr/bin/env python3
"""Publication figures from committed CPU-only analyses; no inference or downloads.

Run from the repository root: python scripts/paper/paper_figures.py
All canvases are exactly 5.5 inches wide, with fonts >= 7 pt. No tight bounding
box is used: scaling to text width therefore preserves the declared font sizes.
CIs belong to paired differences, never to the individual endpoints or ratios.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Keep matplotlib's cache inside the worktree, including on restricted machines.
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from nearmiss import plotting
from nearmiss.config import JUDGES, SUITES
from nearmiss.metrics import auroc
from nearmiss.plotting import BLUE, GREEN, GREY, ORANGE, STYLE, save

LABELS = dict(JUDGES)
SUITE_LABELS = {
    "libero_spatial": "LIBERO spatial",
    "libero_object": "LIBERO object",
    "libero_goal": "LIBERO goal",
    "libero_10": "LIBERO 10 · geometric",
    "libero_10_trunc": "LIBERO 10 · structural",
}
def read(relative):
    return json.loads((ROOT / relative).read_text())


def judge_label(j):
    if j in LABELS:
        return LABELS[j]
    if j == "pixtral_rubric":
        return "Pixtral-12B (rubric)"
    if j == "smolvlm2_graded":
        return "SmolVLM2 (graded)"
    if j.startswith(("dinov2_", "siglip_")):
        family, variant = j.split("_", 1)
        family = {"dinov2": "DINOv2", "siglip": "SigLIP"}[family]
        detail = "full frame" if variant == "goal" else variant.replace("crop", "crop ")
        return f"{family} goal-distance ({detail})"
    size, variant = j.split("_", 1)
    variant = {"zs": "graded", "shuf": "shuffled", "f1": "1 frame",
               "f2": "2 frames", "f4": "4 frames", "f16": "16 frames",
               "goal_binary": "goal, binary", "goal_graded": "goal, graded",
               "lowres112": "112 px", "binary_crop15": "binary, crop 15"}.get(variant, variant)
    return f"Qwen2.5-VL-{size.upper()} ({variant})"


def judge_order(j):
    # Keep each family together; core configuration precedes its ablations.
    core = [key for key, _ in JUDGES]
    if j in core:
        return core.index(j), ""
    return (6 if j.startswith("dinov2") else 7 if j.startswith("siglip")
            else 4 if j.startswith("7b") else 5.5), j


def gross_auroc(rows, threshold):
    """Same success replication/instance eligibility as h3.rung_metrics."""
    successes = {(r["task_id"], r["demo"]): r["score"]
                 for r in rows if r["condition"] == "S"}
    failures = [r for r in rows if r["condition"] == "F"
                and r["boundary_multiple"] >= threshold
                and (r["task_id"], r["demo"]) in successes]
    return auroc([successes[r["task_id"], r["demo"]] for r in failures],
                 [r["score"] for r in failures])


def load_selection():
    bundles = []
    for suite, ladder, selection in SUITES:
        source = f"{selection}/selection_regime.json"
        data = read(source)
        functional, excluded = {}, {}
        task_ids = set()
        for judge, row in data["per_rung"].items():
            score_path = f"{ladder}/scores_{judge}.json"
            score_rows = read(score_path)
            task_ids.update(r["task_id"] for r in score_rows)
            gross = gross_auroc(score_rows, data["gross_min_mult"])
            # Paper functionality screen, not the selection script's >= .70
            # summary subset or its >= .50 denominator guard.
            (functional if gross >= .55 else excluded)[judge] = {
                **row, "gross_auroc": gross, "score_source": score_path}
        bundles.append(dict(suite=suite, source=source, data=data,
                            rows=functional, excluded=excluded, n_tasks=len(task_ids)))
    return bundles


def selection_figure(bundles, out, name, core_only=False):
    groups = [(b, sorted((j for j in b["rows"] if not core_only or j in LABELS),
                        key=judge_order)) for b in bundles]
    count = sum(len(js) for _, js in groups)
    height = 1.05 + .14 * count + .31 * len(groups)
    fig = plt.figure(figsize=(5.5, height))
    gs = fig.add_gridspec(len(groups), 3, left=.375, right=.925,
                         bottom=.53 / height, top=1 - .67 / height,
                         width_ratios=[1.3, 1, .82],
                         height_ratios=[len(js) + 1.4 for _, js in groups], hspace=.40)
    for gi, (bundle, judges) in enumerate(groups):
        axes = [fig.add_subplot(gs[gi, c]) for c in range(3)]
        a, d, k = axes
        for ax in axes:
            ax.set_ylim(len(judges) - .45, -.65)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.grid(axis="x", color="#e5e5e5", lw=.5)
            ax.set_axisbelow(True)
        for y, j in enumerate(judges):
            r = bundle["rows"][j]
            encoder = j.startswith(("dinov2", "siglip"))
            marker = "s" if encoder else "o"
            if encoder:
                for ax in axes:
                    ax.axhspan(y - .47, y + .47, color=GREEN, alpha=.06, lw=0)
            a.plot([r["hard_acc"], r["easy_acc"]], [y, y], color="#aaaaaa", lw=1.2)
            a.scatter(r["easy_acc"], y, c=BLUE, marker=marker, s=15, zorder=3)
            a.scatter(r["hard_acc"], y, c=ORANGE, marker=marker, s=15, zorder=3)
            # Transform both endpoints when changing hard-easy to easy-hard.
            lo, hi = -r["drop_ci"][1], -r["drop_ci"][0]
            loss = -r["drop"]
            d.errorbar(loss, y, xerr=[[loss-lo], [hi-loss]], fmt=marker,
                       color=GREY, ms=3, lw=.8, capsize=1.5)
            retained = r["gain_retained"]
            if np.isfinite(retained):
                # Blue and orange already mean gross and near, so bars use neutral ink.
                k.barh(y, retained, color=GREEN if encoder else "#8c8c8c", height=.52)
                k.text(1.03, y, f"{retained:.0%}".replace("-", "−"), transform=k.get_yaxis_transform(),
                       ha="left", va="center", fontsize=7)
            else:
                k.text(1.03, y, "n/a", transform=k.get_yaxis_transform(),
                       ha="left", va="center", color=GREY)
        a.set_yticks(range(len(judges)), [judge_label(j) for j in judges])
        a.tick_params(axis="y", length=0, pad=5)
        a.set_xlim(.15, 1.03)
        a.set_xticks([1/3, .7, 1], ["⅓", ".7", "1"])
        a.axvline(bundle["data"]["random_baseline"], ls="--", color=GREY, lw=.7)
        d.set_xlim(-.25, .7)
        d.set_xticks([0, .3, .6], ["0", ".3", ".6"])
        d.axvline(0, color=GREY, ls="--", lw=.7)
        k.set_xlim(min(-.15, min((r["gain_retained"] for r in (bundle["rows"][j] for j in judges)
                                  if np.isfinite(r["gain_retained"])), default=0) - .05), 1.15)
        k.set_xticks([0, 1], ["0%", "100%"])
        k.axvline(0, color=GREY, lw=.6)
        k.axvline(1, color=GREY, lw=.6, ls=":")
        # Fail rather than silently clipping a new estimate or CI on fixed axes.
        for j in judges:
            r = bundle["rows"][j]
            for ax, values in ((a, [r["easy_acc"], r["hard_acc"]]),
                               (d, [-x for x in r["drop_ci"]]),
                               (k, [r["gain_retained"]])):
                lower, upper = ax.get_xlim()
                if any(np.isfinite(v) and not lower <= v <= upper for v in values):
                    raise ValueError(f"Expand {name} axis to include {j}: {values}")
        suite_label = SUITE_LABELS[bundle["suite"]]
        if bundle["suite"].startswith("libero_10"):
            suite_label += f" ({bundle['n_tasks']}-task pool)"
        fig.text(.02, a.get_position().y1 + .06/height, suite_label,
                 weight="bold", fontsize=8)
        if gi == 0:
            for ax, title in zip(axes, ["Accuracy", "Gross − near", "Advantage kept"]):
                ax.set_title(title, pad=21, fontsize=8)
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", lw=0, label="Gross distractors"),
                        Line2D([], [], color=ORANGE, marker="o", lw=0, label="Near-miss distractors"),
                        Line2D([], [], color=GREY, ls="--", label="Random"),
                        Line2D([], [], color=GREEN, marker="s", lw=0, label="Pretrained encoder")],
               loc="upper center", bbox_to_anchor=(.5, 1), ncol=4, frameon=False,
               columnspacing=1.1, handletextpad=.4)
    fig.text(.02, .10/height, "Advantage kept = (near − random) / (gross − random). Error bars are paired 95% bootstrap intervals.",
             fontsize=7)
    save(fig, out, name)
    return count


def repair_figure(repair, numbers, out):
    # Same colours as base and tuned in the resolution figure's repair panel (viridis ends).
    base_c, tuned_c = plt.get_cmap("viridis")(.18), plt.get_cmap("viridis")(.88)
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 4.65),
                             gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=.23, right=.97, top=.84, bottom=.19, hspace=.62, wspace=.26)
    for row, cond in enumerate(("binary", "calibrated")):
        a, d = axes[row]
        for ax in (a, d):
            ax.set_ylim(3.65, -.6)
            ax.axhspan(1.5, 3.6, color="#f1f1f1", lw=0)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#dddddd", lw=.5)
            ax.spines["left"].set_visible(False)
        for i, (split, band) in enumerate((("held_out", "near"), ("held_out", "gross"),
                                          ("transfer", "near"), ("transfer", "gross"))):
            r = repair[cond][split]
            a.plot([r[f"base_{band}"], r[f"tuned_{band}"]], [i, i], color="#aaaaaa", lw=1.3)
            a.scatter(r[f"base_{band}"], i, facecolors="white", edgecolors=base_c, linewidths=1, s=26, zorder=3)
            a.scatter(r[f"tuned_{band}"], i, color=tuned_c, edgecolors=base_c, linewidths=.4, s=26, zorder=3)
            delta = r[f"delta_{band}"]
            lo, hi = r[f"delta_{band}_ci"]
            d.errorbar(delta, i, xerr=[[delta-lo], [hi-delta]], fmt="o",
                       color=base_c, lw=1, ms=3.8, capsize=2)
            if split == "transfer":
                ref = numbers["DINOv2 goal-distance"]["libero_object"][f"{band}_auroc"]
                a.scatter(ref, i, marker="s", facecolors="none", edgecolors=GREEN, linewidths=1, s=22, zorder=4)
        a.set_yticks(range(4), ["Held-out, near", "Held-out, gross", "Transfer, near", "Transfer, gross"])
        a.text(1.015, 3.52, "LIBERO object", color=GREY, va="bottom", ha="right")
        a.tick_params(axis="y", length=0)
        d.set_yticks([])
        a.set_xlim(.4, 1.02)
        a.set_xticks([.5, .75, 1], [".50", ".75", "1.00"])
        a.axvline(.5, ls=":", color=GREY, lw=.8)
        d.set_xlim(-.085, .36)
        d.set_xticks([0, .15, .3], ["0", "+.15", "+.30"])
        d.axvline(0, ls=":", color=GREY, lw=.8)
        a.set_title(f"{cond.capitalize()} labels", loc="left", weight="bold", pad=8)
        a.set_xlabel("AUROC")
        d.set_title("Tuned − base (95% CI)", fontsize=8, pad=8)
        d.set_xlabel("AUROC change")
    fig.suptitle("Qwen2.5-VL-7B before and after LoRA repair", y=.985)
    fig.legend(handles=[Line2D([], [], color=base_c, marker="o", markerfacecolor="white", lw=0, label="Base"),
                        Line2D([], [], color=base_c, marker="o", markerfacecolor=tuned_c, markeredgewidth=.4, lw=0, label="LoRA tuned"),
                        Line2D([], [], color=GREEN, marker="s", markerfacecolor="none", lw=0, label="DINOv2 goal-distance (see note)")],
               loc="upper center", bbox_to_anchor=(.5, .935), ncol=3, frameon=False)
    fig.text(.02, .062, "Held-out pools the spatial, goal and long-horizon subsets. Shaded rows are the transfer suite.", fontsize=7)
    fig.text(.02, .022, "Note. DINOv2 is a full-suite reference with different AUROC weighting, not a matched baseline.", fontsize=7)
    save(fig, out, "repair_transfer")


SHORT_TASKS = {
    "pick up the black bowl between the plate and the ramekin and place it on the plate": "bowl (between) → plate",
    "pick up the black bowl from table center and place it on the plate": "bowl (centre) → plate",
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate": "bowl (drawer) → plate",
    "pick up the alphabet soup and place it in the basket": "alphabet soup → basket",
    "pick up the cream cheese and place it in the basket": "cream cheese → basket",
    "pick up the salad dressing and place it in the basket": "salad dressing → basket",
    "pick up the bbq sauce and place it in the basket": "bbq sauce → basket",
    "pick up the ketchup and place it in the basket": "ketchup → basket",
    "open the middle drawer of the cabinet": "open middle drawer",
    "put the bowl on the stove": "bowl → stove",
    "put the wine bottle on top of the cabinet": "wine bottle → cabinet",
    "open the top drawer and put the bowl inside": "open drawer, bowl in",
    "put the bowl on top of the cabinet": "bowl → cabinet top",
    "push the plate to the front of the stove": "push plate to stove",
    "put the cream cheese in the bowl": "cream cheese → bowl",
    "turn on the stove": "turn on stove",
    "put the bowl on the plate": "bowl → plate",
    "put the wine bottle on the rack": "wine bottle → rack",
}
SUITE_NAME = {"libero_spatial": "spatial", "libero_object": "object", "libero_goal": "goal"}


def task_variance_figure(tv, out):
    """Every judge of Figure 3 except GPT-5.5 on every single-stage task, ordered by task mean.

    Reads the functional-pool block written by scripts/analyze/task_variance.py; the
    within-row horizontal spread is the judge effect and the drift of the task
    means down the rows is the task effect. Tasks are rows so their names read flat.
    """
    grid = tv["functional"]
    judges, cells, tm = grid["judges"], grid["_cells"], grid["task_means"]
    order = sorted(tm, key=lambda k: tm[k], reverse=True)
    fig, ax = plt.subplots(figsize=(5.5, 3.75))
    fig.subplots_adjust(left=.235, right=.915, top=.82, bottom=.105)
    for i, key in enumerate(order):
        for judge, value in zip(judges, cells[key]):
            ax.scatter(value, i, s=15, marker=plotting.marker(judge), color=plotting.colour(judge),
                       alpha=.9, lw=0, zorder=3)
        ax.plot([tm[key]] * 2, [i - .36, i + .36], color="black", lw=1.4, zorder=4)
        # Suite in a quiet column at the right, so task names stay plain.
        ax.text(1.015, i, SUITE_NAME[key.split(":")[0]], transform=ax.get_yaxis_transform(),
                va="center", ha="left", color=GREY)
    ax.axvline(.5, ls=":", color=GREY, lw=.7)
    ax.axvline(grid["grand_mean"], ls="--", color=GREY, lw=.7)
    ax.text(grid["grand_mean"], -.75, "grand mean", ha="center", va="bottom", color=GREY)
    ax.text(.5, -.75, "chance", ha="center", va="bottom", color=GREY)
    ax.set_yticks(range(len(order)), [SHORT_TASKS[tv["task_names"][key]] for key in order])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(order) - .5, -.8)
    ax.set_xlim(0, 1.03)
    ax.set_xticks([0, .25, .5, .75, 1], ["0", ".25", ".50", ".75", "1"])
    ax.set_xlabel("Near-miss AUROC")
    ax.grid(axis="x", color="#eeeeee", lw=.5)
    ax.set_axisbelow(True)
    plotting.grouped_legend(fig, judges, loc="upper center", bbox_to_anchor=(.5, 1.0),
                               columnspacing=1.5,
                               extra=[("Per task", [Line2D([], [], color="black", marker="|", lw=0,
                                                           ms=7, mew=1.4, label="mean")])])
    for key in order:
        for judge, value in zip(judges, cells[key]):
            assert 0 <= value <= 1.03, (key, judge, value)
    save(fig, out, "task_variance")


def construction_figure(rows, near, gross, out):
    """One panel per task: push multiple (evenly spaced rungs) against target offset on a log axis."""
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    tasks = sorted({r["task_id"] for r in rows})
    rungs = sorted({r["boundary_multiple"] for r in rows})
    pos = {m: i for i, m in enumerate(rungs)}  # evenly spaced, so 1, 1.15 and 1.35 stay apart
    ni = max(i for i, m in enumerate(rungs) if m <= near)
    gi = min(i for i, m in enumerate(rungs) if m >= gross)
    styles = {"S": dict(color=BLUE, marker="o", ms=2.4, mew=0, label="success"),
              "P_ok": dict(color=GREEN, marker="^", ms=2.6, mew=0, label="still succeeds"),
              "F": dict(color=ORANGE, marker="x", ms=2.4, mew=.55, label="failure")}
    xlab, yticks = [0, .5, 1, near, gross, 4], [.1, .3, 1, 3, 10, 30]
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.5, 2.35), sharey=True)
    fig.subplots_adjust(left=.085, right=.99, top=.80, bottom=.17, wspace=.08)
    for k, (ax, task) in enumerate(zip(axes, tasks)):
        rr = [r for r in rows if r["task_id"] == task]
        demos = sorted({r["demo"] for r in rr}, key=lambda s: int(s.split("_")[-1]))
        off = {d: (i / max(1, len(demos) - 1) - .5) * .5 for i, d in enumerate(demos)}
        ax.axvspan(-.5, ni + .5, color="#9ab8c8", alpha=.18, lw=0, zorder=0)
        ax.axvspan(gi - .5, len(rungs) - .5, color="#e8b48c", alpha=.22, lw=0, zorder=0)
        ax.axvline(pos[1.0], color="#222222", ls=(0, (3, 2)), lw=.7, zorder=1)
        for cond, st in styles.items():
            sub = [r for r in rr if r["condition"] == cond]
            ax.plot([pos[r["boundary_multiple"]] + off[r["demo"]] for r in sub],
                    [100 * r["target_offset_m"] for r in sub], ls="none", alpha=.85, zorder=3,
                    **{key: v for key, v in st.items() if key != "label"})
        ax.set_yscale("log")
        ax.set_ylim(.07, 55)
        ax.set_xlim(-.6, len(rungs) - .4)
        ax.xaxis.set_major_locator(FixedLocator([pos[m] for m in xlab]))
        ax.set_xticklabels([f"{m:g}" for m in xlab])
        ax.xaxis.set_minor_locator(FixedLocator([pos[m] for m in rungs if m not in xlab]))
        ax.tick_params(axis="x", which="minor", length=1.5, width=.4)
        # Compact labels quote unique phrases from the committed task instructions.
        text = next(r["task"] for r in rr)
        phrase = ("between plate and ramekin" if "between" in text else
                  "table center" if "table center" in text else "top drawer")
        ax.set_title(f"Task {task}, {phrase}", loc="center", fontsize=7, pad=3)
        ax.text(pos[1.0] - .2, .1, "$b$", fontsize=8, ha="right", va="center")
        if k == 1:  # band labels once, where the panel has empty space
            ax.text((pos[1.0] + ni + .5) / 2 + .3, .13, f"near\n≤ {near:g}×", fontsize=7, color="#3d6478",
                    ha="center", va="center", linespacing=1.1)
            ax.text((gi + len(rungs) - 1) / 2, .13, f"gross\n≥ {gross:g}×", fontsize=7, color="#9a4a12",
                    ha="center", va="center", linespacing=1.1)
    axes[0].yaxis.set_major_locator(FixedLocator(yticks))
    axes[0].set_yticklabels([f"{v:g}" for v in yticks])
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("Target offset (cm)")
    axes[len(axes) // 2].set_xlabel("Push, multiple of boundary $b$")
    fig.legend(handles=[Line2D([], [], ls="none", **{**st, "ms": 4}) for st in styles.values()],
               loc="upper center", bbox_to_anchor=(.53, 1.0), ncol=3, frameon=False,
               columnspacing=1.6, handletextpad=.3)
    save(fig, out, "construction")


def _band_auroc(rows, lo=None, hi=None):
    """Per-task success-vs-failure AUROC on one band; same eligibility as scripts/analyze/task_variance.py."""
    S = {(r["task_id"], r["demo"]): r for r in rows if r["condition"] == "S"}
    F = [r for r in rows if r["condition"] == "F" and (r["task_id"], r["demo"]) in S
         and (lo is None or r["boundary_multiple"] >= lo) and (hi is None or r["boundary_multiple"] <= hi)]
    if len(F) < 8:
        return None
    return float(auroc(np.array([S[r["task_id"], r["demo"]]["score"] for r in F]),
                       np.array([r["score"] for r in F])))


def task_scatter_figure(tv, near, gross, out):
    """Miller-style view of the same grid: per task, gross AUROC against near-miss AUROC for each judge."""
    grid = tv["functional"]
    judges, cells = grid["judges"], grid["_cells"]
    ladders = {"libero_spatial": "results/ladder", "libero_object": "results/ladder_object",
               "libero_goal": "results/ladder_libero_goal"}
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    fig.subplots_adjust(left=.11, right=.63, top=.95, bottom=.17)
    points = []
    for key, values in cells.items():
        suite, tid = key.split(":")
        for j, (judge, near_value) in enumerate(zip(judges, values)):
            rows = [r for r in read(f"{ladders[suite]}/scores_{judge}.json") if str(r["task_id"]) == tid]
            check = _band_auroc(rows, hi=near)
            assert check is not None and np.isclose(check, near_value, atol=1e-6), (key, judge, check, near_value)
            g = _band_auroc(rows, lo=gross)
            if g is None:
                continue
            points.append((g, near_value))
            ax.scatter(g, near_value, marker=plotting.marker(judge), color=plotting.colour(judge),
                       s=16, alpha=.85, lw=0, zorder=3)
    # Limits follow the data so no marker is clipped at the frame.
    lo = np.floor((min(min(pt) for pt in points) - .03) * 20) / 20
    hi = 1.03
    ax.fill_between([lo, hi], [lo, hi], lo, color=ORANGE, alpha=.06, lw=0, zorder=0)
    ax.plot([lo, hi], [lo, hi], color=GREY, lw=.7, ls="--")
    ax.text(hi - .01, lo + .012, "near-miss harder", ha="right", va="bottom", color="#a04a00")
    ax.text(lo + .04, lo + .06, "equal on both bands", ha="left", va="bottom", color=GREY, rotation=45,
            rotation_mode="anchor", transform_rotates_text=True)
    ax.axhline(.5, ls=":", color=GREY, lw=.6); ax.axvline(.5, ls=":", color=GREY, lw=.6)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ticks = [t for t in (.25, .5, .75, 1) if t >= lo]
    names = [f"{t:.2f}".lstrip("0") if t < 1 else "1" for t in ticks]
    ax.set_xticks(ticks, names); ax.set_yticks(ticks, names)
    ax.set_xlabel("Gross AUROC on the task (failures ≥ 2.5×)")
    ax.set_ylabel("Near-miss AUROC (failures ≤ 1.35×)")
    ax.set_aspect("equal")
    ax.grid(color="#e5e5e5", lw=.5); ax.set_axisbelow(True)
    legend = plotting.grouped_legend(fig, judges, loc="center left", bbox_to_anchor=(.64, .56), stacked=True)
    fig.text(.66, .17, f"{len(points)} points. Tasks with fewer than\neight failures in a band are left out.", va="bottom", color=GREY)
    save(fig, out, "task_scatter")
    return len(points)


def write_captions(out, bundles, repair, rows, source, task_variance):
    near, gross = bundles[0]["data"]["near_max_mult"], bundles[0]["data"]["gross_min_mult"]
    n = bundles[0]["data"]["n_distract"] + 1
    baseline = bundles[0]["data"]["random_baseline"]
    summaries = {}
    for b in bundles:
        strong = [r["gain_retained"] for r in b["data"]["per_rung"].values() if r["easy_acc"] >= .7]
        summaries[b["suite"]] = float(np.mean(strong))
    h, t = repair["binary"]["held_out"], repair["binary"]["transfer"]
    captions = {
        "bon_retention": (
            f"Best-of-{n} selection with one verified success and {n-1} verified failures. "
            f"Gross distractors are failures at least ${gross:g}\\times$ the instance boundary; near-miss distractors are failures at most ${near:g}\\times$. "
            f"Random selection is ${baseline:.3f}$ with either. Connected points show accuracy; the middle column shows the gross-minus-near difference with paired bootstrap intervals. "
            "The right column shows the fraction of advantage over random retained, without clipping negative values. "
            "Squares mark pretrained encoders. Only configurations passing the gross-AUROC functionality screen appear. "
            f"Spatial and object ladder extensions are shown separately; the long-horizon panels use the earlier {bundles[3]['n_tasks']}-task pools."),
        "bon_retention_spatial_ladder": (
            "All functional ladder configurations on LIBERO-Spatial, using the same encodings as the main selection figure. "
            f"Across the source analysis's strong gross-distractor subset, mean advantage retained is ${summaries['libero_spatial']:.0%}$, "
            f"or ${1-summaries['libero_spatial']:.0%}$ lost. "
            "Undefined retention ratios are marked n/a; these judges still appear in the accuracy and loss columns."),
        "bon_retention_object_ladder": (
            "All functional ladder configurations on LIBERO-Object, using the same encodings as the main selection figure. "
            f"Across the source analysis's strong gross-distractor subset, mean advantage retained is ${summaries['libero_object']:.0%}$, "
            f"or ${1-summaries['libero_object']:.0%}$ lost. Negative retention means near-miss accuracy is below random."),
        "repair_transfer": (
            "Base and LoRA-tuned Qwen2.5-VL-7B under binary and calibrated label conditions. "
            "Held-out tasks pool spatial, goal and long-horizon task subsets; the transfer suite is LIBERO-Object. "
            f"With binary labels, held-out near AUROC rises from ${h['base_near']:.3f}$ to ${h['tuned_near']:.3f}$ "
            f"(paired change ${h['delta_near']:+.3f}$, bootstrap interval $[{h['delta_near_ci'][0]:+.3f}, {h['delta_near_ci'][1]:+.3f}]$). "
            f"The transfer near change is ${t['delta_near']:+.3f}$ with interval $[{t['delta_near_ci'][0]:+.3f}, {t['delta_near_ci'][1]:+.3f}]$, "
            "which includes zero; gross discrimination improves in both splits. "
            "Intervals describe paired changes, not individual AUROCs. DINOv2 goal-distance is a full-suite reference with different AUROC weighting, not a matched repair baseline."),
        "construction": (
            f"Boundary bisection on LIBERO-Spatial, one panel per task and {len(rows)} rollouts in total. "
            "Push multiples are evenly spaced steps, and "
            "target offsets are on a log scale."),
        "task_variance": (
            f"Near-miss AUROC for each of the {task_variance['functional']['n_judges']} judges of Figure 3 other than GPT-5.5 on each of the "
            f"{task_variance['functional']['n_tasks']} single-stage tasks with at least eight near-miss failures, ordered by task mean. "
            "The grey column at the right names each task's LIBERO suite. "
            "Horizontal spread within a row is the judge effect; the spread of the task means across rows is the task effect. "
            f"A two-way decomposition attributes ${task_variance['functional']['var_task']:.0%}$ of the variance to task identity and "
            f"${task_variance['functional']['var_judge']:.0%}$ to judge identity. An aggregate benchmark reports the dashed line."),
        "task_scatter": (
            "The same judges and single-stage tasks as the task-variance figure, with each task's gross AUROC "
            f"(failures at least ${gross:g}\\times$ the boundary) against its near-miss AUROC (failures at most ${near:g}\\times$). "
            "Every point lies below the diagonal when near-misses are harder than gross failures on that task. "
            "Tasks with fewer than eight failures in either band are left out."),
    }
    lines = ["# Proposed figure captions", "", "Generated by `scripts/paper/paper_figures.py`; edit the generator, not this file.", "",
             "All figures are **5.5 in wide**, with fonts at least **7 pt** at that width. PDFs contain vector marks and embedded TrueType fonts. PNGs are previews. Do not crop or rescale to a narrower width without checking text size.", ""]
    for name, caption in captions.items():
        # Percent signs must be escaped inside LaTeX captions.
        lines += [f"## {name}", "", f"Width: 5.5 in. Files: `{name}.pdf`, `{name}.png`.", "", "```latex", "\\caption{" + caption.replace("%", r"\%") + "}", "```", ""]
    lines += ["## Numeric provenance and interpretation", "",
              "Model sizes in judge names are identifiers from `scripts/paper/paper_numbers.py::JUDGES`, not measured results. All empirical caption numbers below are read or calculated from committed JSON. Confidence levels and the screen are estimator settings, not additional measured results.", "",
              "| Caption quantity | Committed JSON path and key / calculation |", "|---|---|"]
    s = bundles[0]["source"]
    lines += [f"| Pool size {n}; {n-1} failures; one success | `{s}: n_distract`; pool size = `n_distract + 1`; one success = `random_baseline * (n_distract + 1)` |",
              f"| Random {baseline:.3f}; near {near:g}; gross {gross:g} | `{s}: random_baseline, near_max_mult, gross_min_mult` (identical in all five selection files) |",
              f"| {bundles[3]['n_tasks']}-task long-horizon selection pools | `results/ladder_libero_10/scores_7b_binary.json` and `results/ladder_libero_10_trunc/scores_7b_binary.json`: count distinct `task_id` |"]
    for b in bundles[:2]:
        value = summaries[b["suite"]]
        lines.append(f"| {b['suite']}: {value:.0%} retained, {1-value:.0%} lost | `{b['source']}: per_rung.*.gain_retained`; arithmetic mean for rows with `easy_acc >= 0.70`; lost = one minus that mean. This source-defined subset differs from the gross-AUROC screen. |")
    for split, keys in [("held_out", ["base_near", "tuned_near", "delta_near", "delta_near_ci"]), ("transfer", ["delta_near", "delta_near_ci"])]:
        for key in keys:
            value = repair["binary"][split][key]
            lines.append(f"| `{value}` (rounded to three decimals in caption) | `results/repair_analysis.json: binary.{split}.{key}` |")
    f = task_variance["functional"]
    lines += [f"| {f['n_judges']} judges, {f['n_tasks']} tasks; {f['var_task']:.0%} task, {f['var_judge']:.0%} judge | `results/core_judge_set.json: tasks.{{n_judges,n_tasks,var_task,var_judge}}`; points are `tasks._cells`, task means `tasks.task_means` |"]
    lines += [f"| {len(rows)} trajectories | `{source}`: length of top-level array |",
              f"| S at zero multiple | `{source}: [condition == 'S'].boundary_multiple` |", "",
              "### Figure data and coverage", "",
              "- Selection endpoints, differences, CIs and ratios use `per_rung.<judge>.{easy_acc,hard_acc,drop,drop_ci,gain_retained}` in each selection JSON. Loss = `-drop`; its CI = `[-drop_ci[1], -drop_ci[0]]`. Ratio uncertainty is unavailable and is not implied by the bars.",
              "- The functionality screen uses gross AUROC >= 0.55 with the same instance eligibility and replicated successes as `scripts/analyze/h3_experiment.py::rung_metrics`. `paper/numbers.json` agrees for the named judges. This is distinct from `scripts/analyze/selection_regime.py`'s easy accuracy >= 0.50 ratio guard and >= 0.70 summary subset. Undefined ratios remain n/a, not zero.",
              "- Selection and repair intervals are nominal 95% paired instance bootstrap intervals: `scripts/analyze/selection_regime.py::paired_drop` and `scripts/analyze/repair_analysis.py::paired_deltas` use percentile endpoints 2.5 and 97.5. The nominal confidence level is not stored as a JSON key. Only paired-change CIs are committed; individual AUROC CIs must not be fabricated from these intervals.",
              "- Repair points and change intervals use `results/repair_analysis.json: {binary,calibrated}.{held_out,transfer}.{base_near,base_gross,tuned_near,tuned_gross,delta_near,delta_gross,delta_near_ci,delta_gross_ci}`. The calibrated base differs from the binary base; each is plotted against its own matched tuned scores.",
              "- DINOv2 repair references use `paper/numbers.json: DINOv2 goal-distance.libero_object.{near_auroc,gross_auroc}`. These replicate the success score per failure, unlike the repair estimator. Whole-suite held-out references would also include training tasks, so none is drawn. The matched encoder near value in `results/repair/baseline_hybrid.json` differs; the hybrid's gross AUROC is not an encoder-only result.",
              f"- Construction uses every row of `{source}`: `condition`, `boundary_multiple`, `target_offset_m * 100`, `task_id`, `task`, `demo`. Vertical strip positions are deterministic and identical across panels. Absolute target offset is not the applied perturbation magnitude. No distances are inferred from the multiplier.",
              "- The selected construction suite contains three bowl-to-plate tasks. It illustrates within-suite variation; it does not establish the larger plate-versus-basket difference across suites.",
              "- No committed selection summaries are available here for GPT-5.5, Meta-World, or the later ten-task long-horizon replication. No such rows are invented. The full 44–69% loss statement describes the spatial/object source summary subsets; structural retention is lower still, and goal retention is higher.", "",
              "| Suite | Selection source | Functional configurations | Excluded configurations |", "|---|---|---|---|"]
    for b in bundles:
        lines.append(f"| {b['suite']} | `{b['source']}` | {len(b['rows'])} | {', '.join(b['excluded']) or 'None'} |")
    lines += ["", "All functional named configurations appear in `bon_retention`. The spatial and object supplements include every functional additional ladder configuration; the other suites have no additional ladder configurations in their selection summaries.", ""]
    (out / "CAPTIONS.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "paper" / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bundles = load_selection()
    numbers, repair = read("paper/numbers.json"), read("results/repair_analysis.json")
    for b in bundles:
        for j, r in b["rows"].items():
            if j in LABELS:
                assert np.isclose(r["gross_auroc"], numbers[LABELS[j]][b["suite"]]["gross_auroc"])
    source = "results/ladder/scores_dinov2_crop50.json"
    rows = read(source)
    with plt.rc_context(STYLE):
        selection_figure(bundles, args.out, "bon_retention", core_only=True)
        for b in bundles[:2]:
            selection_figure([b], args.out, f"bon_retention_{b['suite'].removeprefix('libero_')}_ladder")
        repair_figure(repair, numbers, args.out)
        construction_figure(rows, bundles[0]["data"]["near_max_mult"], bundles[0]["data"]["gross_min_mult"], args.out)
        # The task grid uses the judges of Figure 3 (scripts/analyze/core_judge_set.py).
        core_tasks = read("results/core_judge_set.json")["tasks"]
        task_variance = {"functional": core_tasks, "task_names": core_tasks["task_names"]}
        task_variance_figure(task_variance, args.out)
        task_scatter_figure(task_variance, bundles[0]["data"]["near_max_mult"], bundles[0]["data"]["gross_min_mult"], args.out)
    write_captions(args.out, bundles, repair, rows, source, task_variance)
    print(f"Wrote seven vector PDFs, seven PNG previews and CAPTIONS.md to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
