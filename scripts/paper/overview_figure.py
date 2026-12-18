#!/usr/bin/env python3
"""Figure 1: one LIBERO instance at four pushes, one judge, and what it gets. paper/figures/overview.{pdf,png}.

Run from the repository root: python scripts/paper/overview_figure.py [--refresh-frames] [--no-scores]
The frames are the crops in paper/figures/frames/; --refresh-frames rebuilds them from
results/overview_frames/ (scripts/generate/render_overview_frames.py on the GPU cluster). The construction
itself (push, bisection, bands) is in the caption and in the construction figure.
Same canvas contract as scripts/paper/paper_figures.py: 5.5 in wide, fonts >= 7 pt, vector marks.
Colours and markers match the construction figure (S blue circle, P_ok green triangle, F orange x).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nearmiss.plotting import BLUE, GREEN, GREY, ORANGE, STYLE, save

W = 5.5  # inches; every position below is in inches from the bottom left

FRAMES = ROOT / "paper" / "figures" / "frames"
INDEX = ROOT / "results" / "overview_frames" / "index.json"
# One instance (libero_spatial task 0, demo 0), agentview, final frame of each rung.
# 0.75b rather than 0.5b because the paper's still-succeeds AUROC is measured there.
DEMO = "t0_demo_0_agentview"
SHOTS = [("S", "success", BLUE, "no push"),
         ("x0.75", "still succeeds", GREEN, "0.75$b$ push"),
         ("x1.15", "near-miss", ORANGE, "1.15$b$ push"),
         ("x4", "gross failure", ORANGE, "4$b$ push")]
CROP = (270, 250, 510, 490)  # tight square on bowl and plate in the 512 px render

# AUROC of successes against each group on LIBERO spatial. Near and gross are the main
# results table; still-succeeds is paper/tables/appendix_resolution.tex at 0.75x.
READOUT = [("TOPReward (VLM)", [.69, .81, .88]),
           ("DINOv2 (encoder)", [.66, .72, .94])]
IDEAL = ["ideal 0.5", "ideal 1", "ideal 1"]


def offsets_cm():
    """Bowl centre to plate centre per shot, as measured by the simulator."""
    rows = {r["file"]: r for r in json.loads(INDEX.read_text())}
    return [100 * rows[f"{DEMO}_{rung}.png"]["target_offset_m"] for rung, *_ in SHOTS]


def refresh_frames():
    from PIL import Image
    FRAMES.mkdir(parents=True, exist_ok=True)
    for rung, *_ in SHOTS:
        src = ROOT / "results" / "overview_frames" / f"{DEMO}_{rung}.png"
        Image.open(src).convert("RGB").crop(CROP).save(FRAMES / f"{rung}.png", optimize=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--refresh-frames", action="store_true")
    p.add_argument("--no-scores", action="store_true")
    args = p.parse_args()
    if args.refresh_frames:
        refresh_frames()
    fw, gap = 1.28, .1
    fh = fw * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0])
    x0 = (W - 4 * fw - 3 * gap) / 2
    cols = [x0 + i * (fw + gap) for i in range(4)]
    rows = [] if args.no_scores else [.08 + .15 * i for i in range(2, -1, -1)]
    fy = (rows[0] + .32) if rows else .2  # bottom of the frames
    H = fy + fh + .46
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(W, H))

        def text(x, y, s, **kw):
            return fig.text(x / W, y / H, s, **kw)

        for x, (rung, label, c, push), cm in zip(cols, SHOTS, offsets_cm()):
            ax = fig.add_axes([x / W, fy / H, fw / W, fh / H])
            ax.imshow(plt.imread(FRAMES / f"{rung}.png"), interpolation="lanczos")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            text(x + fw / 2, fy + fh + .06, label, color=c, weight="bold", ha="center", va="bottom")
            text(x + fw / 2, fy - .05, f"{push} · {cm:.1f} cm off", color=GREY, ha="center", va="top")

        # The boundary sits between the last success and the first failure.
        bx = cols[1] + fw + gap / 2
        fig.add_artist(plt.Line2D([bx / W] * 2, [(fy - .02) / H, (fy + fh + .27) / H], color="black",
                                  lw=.7, ls=(0, (2, 1.5))))
        text(bx, fy + fh + .3, "boundary $b$", ha="center", va="bottom")

        if rows:
            text(cols[0], rows[0], "AUROC against success", color=GREY, va="center")
            for x, ideal in zip(cols[1:], IDEAL):
                text(x + fw / 2, rows[0], ideal, ha="center", va="center", color=GREY)
            for y, (name, vals) in zip(rows[1:], READOUT):
                text(cols[0], y, name, va="center")
                for x, v in zip(cols[1:], vals):
                    text(x + fw / 2, y, f"{v:.2f}", ha="center", va="center")
        save(fig, ROOT / "paper" / "figures", "overview_noscores" if args.no_scores else "overview")
    print(f"Wrote overview figure, {W} x {H:.2f} in")


if __name__ == "__main__":
    main()
