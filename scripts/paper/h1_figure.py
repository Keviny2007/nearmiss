#!/usr/bin/env python3
"""Figure for Section 4: near-miss and gross-failure AUROC for each judge and suite.

The LIBERO values are those of the appendix table tab:h1 (main.tex). The two
LIBERO-Long panels are computed here from the ten-task replication
(results/ladder_10_r2, results/ladder_10_trunc_r2) with h3.rung_metrics, which pairs
each failure with its own instance's success as on the other suites. The last two
panels are OpenVLA-7B's own failures on LIBERO-Long (results/natural_arm_pooled.json)
and Meta-World (results/ladder_metaworld, results/api_metaworld; near m <= 1.35,
gross m >= 2.5). Run from the
repository root: python3 scripts/paper/h1_figure.py
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

import json
import sys

sys.path.insert(0, str(ROOT / "scripts" / "analyze"))  # the estimators live in the analysis scripts
import h3_experiment as h3
from nearmiss.plotting import STYLE, save

SUITES = ["Spatial", "Object", "Goal", "Long-geo", "Long-str", "OpenVLA", "Meta-World"]
# (label, [(near, gross) per suite or None], suites where the judge fails the screen)
VLMS = [
    ("RoboReward-8B", [(.539, .515), (.655, .873), (.677, .725), (.543, .616), (.526, .588), (.444, .790), None], {0}),
    ("  our prompt", [(.570, .534), (.744, .954), (.690, .738), 0, 0, (.516, .805), None], {0}),
    ("TOPReward", [(.814, .878), (.585, .878), (.686, .783), (.562, .663), (.546, .640), (.598, .902), None], set()),
    ("Qwen3-VL-8B", [(.819, .901), (.613, .894), (.733, .821), (.559, .659), (.525, .606), (.645, .913), None], set()),
    ("Qwen2.5-VL-7B", [(.753, .852), (.477, .865), (.665, .699), (.555, .637), (.508, .568), (.723, .853), (.544, .565)], set()),
    ("GPT-5.5 graded", [(.598, .880), (.620, .889), None, None, None, None, (.480, .544)], {6}),
    ("GPT-5.5 binary", [(.492, .634), (.702, .945), None, None, None, None, (.495, .514)], {6}),
]
ENCODERS = [
    ("DINOv2 encoder", [(.719, .944), (.771, .964), (.715, .923), (.737, .929), (.602, .822), (.613, .923), (.543, .718)], set()),
    ("SigLIP encoder", [(.691, .852), (.741, .929), (.693, .864), (.685, .915), (.579, .802), (.582, .933), (.568, .703)], set()),
]
LONG = {3: "results/ladder_10_r2", 4: "results/ladder_10_trunc_r2"}
JUDGE_ID = {"RoboReward-8B": "roboreward8b", "  our prompt": "roboreward8b_ours",
            "TOPReward": "topreward_q3vl8", "Qwen3-VL-8B": "q3vl8_binary",
            "Qwen2.5-VL-7B": "7b_binary", "DINOv2 encoder": "dinov2_crop50",
            "SigLIP encoder": "siglip_goal"}


def fill_long(rows):
    """Replace the LIBERO-Long entries with values computed from the replication scores."""
    for label, values, _ in rows:
        for k, d in LONG.items():
            path = ROOT / d / f"scores_{JUDGE_ID[label]}.json" if label in JUDGE_ID else None
            if path is None or not path.exists():
                values[k] = None
                continue
            m = h3.rung_metrics(json.loads(path.read_text()))
            values[k] = (round(m["near_auroc"], 3), round(m["gross_auroc"], 3))


NEAR, GROSS, LINK, OFF, RULE = "#D55E00", "#0072B2", "#C9CED6", "#D0D0D0", "#EEEEEE"
GAP = .7  # extra space between the VLM judges and the encoders


def main():
    plt.rcParams.update(STYLE)
    rows = VLMS + ENCODERS
    fill_long(rows)
    ys = [i + (GAP if i >= len(VLMS) else 0) for i in range(len(rows))]
    fig = plt.figure(figsize=(5.5, 2.1))
    grid = fig.add_gridspec(1, len(SUITES) + 1, width_ratios=[1] * 5 + [.25] + [1] * 2,
                            left=.155, right=.985, top=.83, bottom=.15, wspace=.28)
    axes = [fig.add_subplot(grid[0, i]) for i in list(range(5)) + [6, 7]]
    for ax in axes[1:]:
        ax.sharey(axes[0])
        ax.tick_params(labelleft=False)
    for k, ax in enumerate(axes):
        for y in ys:
            ax.axhline(y, color=RULE, lw=.5, zorder=0)
        ax.axvline(.5, color="#999999", lw=.5, ls=(0, (2, 2)), zorder=0)
        for (label, values, off), y in zip(rows, ys):
            if values[k] is None:
                continue
            near, gross = values[k]
            dim = k in off
            ax.plot([near, gross], [y, y], color=OFF if dim else LINK, lw=2.2,
                    solid_capstyle="round", zorder=1)
            ax.scatter(gross, y, s=16, color=OFF if dim else GROSS, lw=0, zorder=3, clip_on=False)
            ax.scatter(near, y, s=16, facecolor="white", edgecolor=OFF if dim else NEAR,
                       lw=1.1, zorder=3, clip_on=False)
        ax.set_title(SUITES[k], pad=4)
        ax.set_xlim(.4, 1.01)
        ax.set_xticks([.5, .75, 1])
        labels = ax.set_xticklabels(["0.5", "", "1"])
        labels[2].set_ha("right")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([])
    # A left-aligned label column, so a prompt variant can sit indented under its model.
    column = blended_transform_factory(fig.transFigure, axes[0].transData)
    for (label, _, _), y in zip(rows, ys):
        indent = label.startswith(" ")
        fig.text(.005 + (.02 if indent else 0), y, label.strip(), transform=column,
                 ha="left", va="center", color="#555555" if indent else "black")
    axes[0].set_ylim(ys[-1] + .6, -.6)
    fig.text((axes[0].get_position().x0 + axes[-1].get_position().x1) / 2, .015,
             "AUROC", ha="center", va="bottom")
    handles = [Line2D([], [], ls="", marker="o", mfc="white", mec=NEAR, mew=1.1, ms=4.5,
                      label="near-miss"),
               Line2D([], [], ls="", marker="o", color=GROSS, ms=4.5, label="gross failure")]
    fig.legend(handles=handles, ncol=2, frameon=False, loc="upper center",
               bbox_to_anchor=((axes[0].get_position().x0 + axes[-1].get_position().x1) / 2, 1.01),
               handletextpad=.2, columnspacing=1.5)
    save(fig, ROOT / "paper" / "figures", "h1_gap")


if __name__ == "__main__":
    main()
