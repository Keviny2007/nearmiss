#!/usr/bin/env python3
"""Render the resolution tables (main text and appendix) from results/resolution/resolution.json.

CPU only; reads the committed JSON and writes paper/tables/resolution_*.tex.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

JUDGES = [
    ("roboreward8b", "RoboReward-8B (as released)"),
    ("roboreward8b_ours", "RoboReward-8B (our prompt)"),
    ("topreward_q3vl8", "TOPReward"),
    ("q3vl8_binary", "Qwen3-VL-8B"),
    ("7b_binary", "Qwen2.5-VL-7B"),
    ("7b_rubric", "Qwen2.5-VL-7B (rubric)"),
    ("pixtral_rubric", "Pixtral-12B (rubric)"),
    ("dinov2_crop50", "DINOv2 goal-distance"),
    ("siglip_goal", "SigLIP goal-distance"),
]
SUITES = [
    ("libero_spatial", r"Spatial"),
    ("libero_object", r"Object"),
    ("libero_goal", r"Goal"),
    ("libero_10", r"Long-geo"),
    ("metaworld", r"MW"),
]
REPAIR = [
    ("repair_base_binary", "base", "binary"),
    ("repair_tuned_binary", "tuned", "binary"),
    ("repair_base_calibrated", "base", "calibrated"),
    ("repair_tuned_calibrated", "tuned", "calibrated"),
]
REPAIR_SUITES = [
    ("pooled_held_out", "Held-out, pooled"),
    ("libero_spatial", r"LIBERO-Spatial, held-out"),
    ("libero_goal", r"LIBERO-Goal, held-out"),
    ("libero_10_r2", r"LIBERO-Long, held-out"),
    ("libero_object", r"LIBERO-Object, unseen"),
]
APPENDIX_SUITES = [
    ("libero_spatial", "LIBERO-Spatial"),
    ("libero_object", "LIBERO-Object"),
    ("libero_goal", "LIBERO-Goal"),
    ("libero_10", "LIBERO-Long, geometric"),
    ("libero_10_trunc", "LIBERO-Long, structural"),
    ("metaworld", "Meta-World"),
]
ENCODERS = {"dinov2_crop50", "siglip_goal"}
# Cells whose gross AUROC sits at the 0.55 screen threshold; the main text treats the family as non-functional there.
BORDERLINE = {("metaworld", "7b_binary")}
# The main-text table reports only the judges of Figure 3.
MAIN_EXCLUDE = {"7b_rubric", "pixtral_rubric"}


def mult(v):
    return "NR" if v is None else f"{v:.2f}"


def rstar(cell, thr="0.75", ci=True):
    r = cell["r_star"].get(thr)
    if r is None or r.get("status") is None or str(r.get("status")).startswith("insufficient"):
        return "insuff."
    s = mult(r["value"])
    if ci and r.get("ci"):
        s += f" [{mult(r['ci'][0])}, {mult(r['ci'][1])}]"
    return s


def pok(cell, x=0.75):
    pts = [p for p in cell["curves"].get("P_ok", []) if abs(p["x"] - x) < 1e-9]
    if not pts:
        return "---"
    p = pts[0]
    return f"{p['auroc']:.2f} [{p['ci'][0]:.2f}, {p['ci'][1]:.2f}]"


def index(data):
    return {(c["suite"], c["judge"], c["cohort"]): c for c in data["cells"]}


def main_table(data):
    cells = index(data)
    lines = [r"\begin{tabular}{l" + "c" * len(SUITES) + "}", r"\toprule",
             "Judge & " + " & ".join(n for _, n in SUITES) + r" \\", r"\midrule"]
    for j, name in JUDGES:
        if j in MAIN_EXCLUDE:
            continue
        if j == "dinov2_crop50":
            lines.append(r"\midrule")
        row = [name]
        for s, _ in SUITES:
            c = cells.get((s, j, "original"))
            if c is None:
                row.append("---")
            elif not c["passes_screen"] and j not in ENCODERS:
                row.append(r"$\dagger$")
            else:
                row.append(rstar(c, ci=False) + (r"$^\dagger$" if (s, j) in BORDERLINE else ""))
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def appendix_table(data):
    cells = index(data)
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Suite & Judge & $r^\ast_{0.75}$ [95\% CI] & $r^\ast_{0.80}$ [95\% CI] & Still-successful AUROC [95\% CI] \\",
             r"\midrule"]
    for s, sname in APPENDIX_SUITES:
        first = True
        for j, name in JUDGES:
            c = cells.get((s, j, "original"))
            if c is None:
                continue
            flag = "" if c["passes_screen"] or j in ENCODERS else r"$^\dagger$"
            lines.append(" & ".join([sname if first else "", name + flag, rstar(c, "0.75"), rstar(c, "0.80"), pok(c)]) + r" \\")
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def repair_table(data):
    cells = index(data)
    ins = {(r["suite"], r["judge"]): r for r in data.get("repair_in_sample", [])}
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Evaluation tasks & Labels & $n$ & Base $r^\ast_{0.75}$ & Tuned $r^\ast_{0.75}$ & Still-successful AUROC, base $\to$ tuned \\",
             r"\midrule"]
    for s, sname in REPAIR_SUITES:
        for readout in ("binary", "calibrated"):
            b = next((c for (ss, jj, co), c in cells.items() if ss == s and jj == f"repair_base_{readout}"), None)
            t = next((c for (ss, jj, co), c in cells.items() if ss == s and jj == f"repair_tuned_{readout}"), None)
            if b is None or t is None:
                continue
            pb, pt = pok(b).split(" [")[0], pok(t).split(" [")[0]
            lines.append(" & ".join([sname if readout == "binary" else "", readout, str(b["n_inst"]), rstar(b), rstar(t), f"{pb} $\\to$ {pt}"]) + r" \\")
    lines.append(r"\midrule")
    for readout in ("binary", "calibrated"):
        b = ins.get(("pooled_training", f"repair_base_{readout}"))
        t = ins.get(("pooled_training", f"repair_tuned_{readout}"))
        if b is None or t is None:
            continue
        pb, pt = pok(b).split(" [")[0], pok(t).split(" [")[0]
        lines.append(" & ".join(["Training tasks" if readout == "binary" else "", readout,
                                 str(b["n_inst"]), "---", "---", f"{pb} $\\to$ {pt}"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def loto_table(data):
    rows = []
    for judge, entry in data["loto"].items():
        r = entry.get("pooled", {}).get("normalised")
        if r and r.get("status") == "estimated":
            rows.append(dict(judge=judge, n_tasks=r["n_tasks"], mse_multiple=r["mse_multiple"], mse_cm=r["mse_cm"],
                             D=r["mse_multiple"] - r["mse_cm"], D_ci=r["difference_ci"], perm_p=r["permutation_p"], verdict=r["verdict"]))
    rows.sort(key=lambda r: r["judge"])
    lines = [r"\begin{tabular}{lcccccl}", r"\toprule",
             r"Judge & Tasks & MSE (multiple) & MSE (cm) & $D$ [95\% CI] & Permutation $p$ & Prediction \\", r"\midrule"]
    names = dict(JUDGES)
    names.update({"repair_base_binary": "Repair base (binary)", "repair_tuned_binary": "Repair tuned (binary)",
                  "repair_base_calibrated": "Repair base (calibrated)", "repair_tuned_calibrated": "Repair tuned (calibrated)",
                  "smolvlm2_graded": "SmolVLM2 (graded)"})
    for r in rows:
        lines.append(" & ".join([names.get(r["judge"], r["judge"]), str(r["n_tasks"]), f"{r['mse_multiple']:.3f}", f"{r['mse_cm']:.3f}",
                                 f"{r['D']:.3f} [{r['D_ci'][0]:.3f}, {r['D_ci'][1]:.3f}]", f"{r['perm_p']:.3f}", r["verdict"]]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "paper/tables")
    a = ap.parse_args()
    data = json.loads((ROOT / "results/resolution/resolution.json").read_text())
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "resolution_main.tex").write_text(main_table(data))
    (a.output_dir / "appendix_resolution.tex").write_text(appendix_table(data))
    (a.output_dir / "appendix_resolution_repair.tex").write_text(repair_table(data))
    (a.output_dir / "appendix_resolution_loto.tex").write_text(loto_table(data))
    print("wrote 4 tables to", a.output_dir)


if __name__ == "__main__":
    main()
