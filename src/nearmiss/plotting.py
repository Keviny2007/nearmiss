"""Shared figure style: judge colours and markers, rc parameters, and the guarded save.

One colour, marker and legend group per judge, shared by every figure that plots judges.

Hue is the base model; shade and position within a family is the variant. The legend is
drawn as one column per family, so readers find a judge by model and then by variant.
"""
from __future__ import annotations

import matplotlib
from matplotlib.lines import Line2D

# Accent colours for non-judge elements (Okabe-Ito).
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"
GREY = "#666666"

# rc parameters for every paper figure: 5.5 inch canvases, fonts >= 7 pt.
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 7,
    "axes.labelsize": 7, "axes.titlesize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "figure.titlesize": 9,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": .5,
    "xtick.major.width": .5, "ytick.major.width": .5,
    "savefig.dpi": 180,
}

# (family header, marker, [(judge key, variant label, colour), ...])
FAMILIES = [
    ("RoboReward-8B", "o", [("roboreward8b", "as released", "#0072B2"),
                            ("roboreward8b_ours", "our prompt", "#56B4E9")]),
    ("Qwen3-VL-8B", "^", [("topreward_q3vl8", "TOPReward", "#D55E00"),
                          ("q3vl8_binary", "binary", "#E69F00")]),
    ("Qwen2.5-VL-7B", "o", [("7b_binary", "binary", "#882E72"),
                            ("7b_rubric", "rubric", "#CC79A7"),
                            # Light before, dark after: the repair pair reads as a change.
                            ("repair_base_binary", "repair, base", "#CC79A7"),
                            ("repair_tuned_binary", "repair, tuned", "#882E72")]),
    ("Pixtral-12B", "D", [("pixtral_rubric", "rubric", "#444444")]),
    ("Encoder", "s", [("dinov2_crop50", "DINOv2", "#009E73"),
                                    ("siglip_goal", "SigLIP", "#7FD1B9")]),
]
# The repair pair shares a base model with the Qwen2.5 judges but is told apart by marker.
MARKER_OVERRIDE = {"repair_base_binary": "v", "repair_tuned_binary": "^"}

JUDGE_STYLE = {}  # judge key -> (colour, marker)
for _, family_marker, members in FAMILIES:
    for key, _, colour in members:
        JUDGE_STYLE[key] = (colour, MARKER_OVERRIDE.get(key, family_marker))


def colour(judge):
    return JUDGE_STYLE[judge][0]


def marker(judge):
    return JUDGE_STYLE[judge][1]


def grouped_legend(fig, judges, line=False, extra=(), stacked=False, **kwargs):
    """Legend with one column per family present in `judges`, headed by the family name.

    `extra` is a list of (header, [handles]) columns appended at the right, for line styles.
    `stacked` puts the families one under another in a single column, for a side legend.
    """
    columns = []
    for header, _, members in FAMILIES:
        present = [(k, label) for k, label, _ in members if k in judges]
        if not present:
            continue
        handles = [Line2D([], [], color=colour(k), marker=marker(k), lw=1 if line else 0,
                          ms=3.2 if line else 4, label=label) for k, label in present]
        columns.append((header, handles))
    columns += list(extra)
    depth = 1 + max(len(h) for _, h in columns)
    blank = lambda label="": Line2D([], [], lw=0, marker=None, label=label)
    handles = []
    for header, hs in columns:
        pad = 0 if stacked else depth - 1 - len(hs)
        handles += [blank(header)] + hs + [blank() for _ in range(pad)]
    kwargs.setdefault("labelspacing", .3)
    legend = fig.legend(handles=handles, ncol=1 if stacked else len(columns), frameon=False,
                        handletextpad=.4, **kwargs)
    headers = {h for h, _ in columns}
    for text in legend.get_texts():
        if text.get_text() in headers:
            text.set_fontweight("bold")
            text.set_x(-12)  # pull headers left over the empty handle slot
    return legend


def save(fig, out, name, creator="scripts/paper/paper_figures.py"):
    import matplotlib.pyplot as plt

    fig.canvas.draw()
    # A clipped artist is an error at publication size, even if a preview looks OK.
    renderer = fig.canvas.get_renderer()
    for artist in fig.findobj(matplotlib.text.Text):
        if artist.get_visible() and artist.get_text():
            assert artist.get_fontsize() >= 7, artist.get_text()
            box = artist.get_window_extent(renderer)
            if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width + 1 or box.y1 > fig.bbox.height + 1:
                raise ValueError(f"Text outside {name} canvas: {artist.get_text()}")
    fig.savefig(out / f"{name}.pdf", metadata={"Creator": creator,
                "CreationDate": None, "ModDate": None})
    fig.savefig(out / f"{name}.png", metadata={"Software": creator})
    plt.close(fig)
