#!/usr/bin/env python3
"""Rebuttal numbers that were first computed in scratch, regenerated from committed files.

Writes results/rebuttal_extras.json. Run from the repository root:
    python scripts/analyze/rebuttal_extras.py

Sections
  variance      task and judge shares of near-miss AUROC variance (agreed labels) for the core
                judges, with GPT-5.5 and Claude added, with Gemini added, and for the API judges alone
  api_families  screen, gap and best-of-3 counts over the 18 API judge-prompt-suite cells
  views         512 px and wrist effects averaged over VLM judges only, on identical rollouts
  repeat_calls  agreement between the Gemini 4 Argon pilot (2026-11-08) and the full run (2026-11-11)
  distance      near-failure distance from the target, and how far distance alone decides the label
"""
from __future__ import annotations

import glob
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

CORE = ["roboreward8b", "roboreward8b_ours", "topreward_q3vl8", "q3vl8_binary", "7b_binary",
        "dinov2_crop50", "siglip_goal"]
GPT_CLAUDE = ["gpt55_binary", "gpt55_zs", "claude_binary", "claude_zs"]
GEMINI = ["gemini_binary", "gemini_zs"]
ENCODERS = {"dinov2_crop50", "siglip_goal"}
SUITES = ["spatial", "object", "goal"]
NEAR_MAX = 1.35
SPATIAL_RULE_M = 0.03


def _task_variance():
    spec = importlib.util.spec_from_file_location("task_variance", ROOT / "scripts/analyze/task_variance.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def variance(results: Path) -> dict:
    tv = _task_variance()
    grid = [(f"libero_{s}", str(results / "relabeled/agreed" / s)) for s in SUITES]
    out = {}
    for name, judges in (("core", CORE), ("core_gpt_claude", CORE + GPT_CLAUDE),
                         ("core_all_api", CORE + GPT_CLAUDE + GEMINI), ("api_only", GPT_CLAUDE + GEMINI),
                         ("gpt_claude_only", GPT_CLAUDE)):
        cells, _ = tv.build_grid(grid, judges)
        r = tv.decompose(cells, judges)
        out[name] = {"n_tasks": r["n_tasks"], "n_judges": r["n_judges"],
                     "task": r["var_task"], "judge": r["var_judge"]}
    return out


def api_families(summary: dict, bounds: dict) -> dict:
    """Counts over judge-prompt-suite cells. `bounds[suite][judge]["control_effect"]` is [est, lo, hi]."""
    out = {}
    for name, judges in (("gpt_claude", GPT_CLAUDE), ("gemini", GEMINI), ("all", GPT_CLAUDE + GEMINI)):
        cells = [(summary[f"libero_{s}"]["judges"][j], bounds[f"libero_{s}"][j]) for j in judges for s in SUITES]
        erased = [1 - c["selection"]["gain_retained"] for c, _ in cells]
        out[name] = {"cells": len(cells),
                     "pass_screen": sum(bool(c["passes_screen"]) for c, _ in cells),
                     "gap_interval_above_zero": sum(c["gap"][1] > 0 for c, _ in cells),
                     "erased_min": min(erased), "erased_max": max(erased),
                     "penalty_significant": sum(b["control_effect"][1] > 0 for _, b in cells)}
    return out


def views(variants: dict) -> dict:
    """Mean change in near AUROC and gap on identical rollouts, over VLM judges functional on both views."""
    out = {}
    for view in ("cam512", "wrist"):
        out[view] = {}
        for suite, x in variants[view].items():
            vlm = [j for j in x["functional_on_both"] if j not in ENCODERS and "identical_rollouts" in x["judges"][j]]
            ids = [x["judges"][j]["identical_rollouts"] for j in vlm]
            out[view][suite] = {"n_judges": len(vlm),
                                "delta_near": float(np.mean([i["delta_near"] for i in ids])),
                                "delta_gap": float(np.mean([i["delta_gap"] for i in ids]))}
    return out


def agreement(first: dict, second: dict) -> dict:
    """Share of rollouts scored in both runs that got the same score. Keys are (suite, traj_id)."""
    keys = [k for k in first if k in second and first[k] is not None and second[k] is not None
            and first[k] == first[k] and second[k] == second[k]]
    same = sum(first[k] == second[k] for k in keys)
    return {"n": len(keys), "same": same,
            "within_one": sum(abs(first[k] - second[k]) <= 1 for k in keys)}


def repeat_calls(results: Path) -> dict:
    out = {}
    for prompt in ("binary", "zs"):
        pilot = {}
        for f in sorted(glob.glob(str(results / f"gemini_pilot/scores_gemini_4_argon_{prompt}__*.json"))):
            suite = Path(f).stem.split("__")[1].replace("_ext", "")
            for r in json.loads(Path(f).read_text()):
                pilot[(suite, r["traj_id"], r.get("demo"), r.get("task_id"))] = r["score"]
        full = {}
        for s in SUITES:
            for r in json.loads((results / f"pooled_{s}/scores_gemini_{prompt}.json").read_text()):
                full[(f"libero_{s}", r["traj_id"], r.get("demo"), r.get("task_id"))] = r["score"]
        out[prompt] = agreement(pilot, full)
    return out


def distance(results: Path) -> dict:
    out = {}
    for s in SUITES:
        rows = json.loads((results / f"relabeled/agreed/{s}/scores_7b_binary.json").read_text())
        rows = [r for r in rows if r.get("target_offset_m") is not None]
        near = [r["target_offset_m"] for r in rows
                if not r["success"] and 0 < r["boundary_multiple"] <= NEAR_MAX]
        o = {"n_with_target": len(rows), "near_failure_median_cm": 100 * float(np.median(near)) if near else None}
        succ = [r["target_offset_m"] for r in rows if r["success"]]
        fail = [r["target_offset_m"] for r in rows if not r["success"]]
        if succ and fail:
            o["success_p95_cm"] = 100 * float(np.percentile(succ, 95))
            o["failure_p05_cm"] = 100 * float(np.percentile(fail, 5))
        if s == "spatial":
            by_task = {}
            for r in rows:
                by_task.setdefault(r["task_id"], []).append((r["target_offset_m"] < SPATIAL_RULE_M) == bool(r["success"]))
            shares = {t: float(np.mean(v)) for t, v in by_task.items()}
            o["rule_3cm_decides_min"] = min(shares.values())
            o["rule_3cm_decides_max"] = max(shares.values())
        out[s] = o
    return out


def main() -> int:
    results = ROOT / "results"
    summary = json.loads((results / "final_labels_summary.json").read_text())["variants"]["agreed"]["suites"]
    checks = json.loads((results / "rebuttal_checks_agreed.json").read_text())
    out = {"variance": variance(results),
           "api_families": api_families(summary, checks["bounds"]),
           "views": views(checks["variants"]),
           "repeat_calls": repeat_calls(results),
           "distance": distance(results)}
    (results / "rebuttal_extras.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
