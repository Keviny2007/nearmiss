#!/usr/bin/env python3
"""Regenerate paper/numbers.json from results/.

The paper's tables are transcribed from this file, and this file is generated —
never hand-edited. A number typed into a .tex has no link to the run that
produced it, and after a rescore the two drift silently. The instance-exclusion
fix alone moved two AUROCs by 0.03 after they had already been written up.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from nearmiss.config import JUDGES, SUITES  # noqa: E402


def main() -> int:
    spec = importlib.util.spec_from_file_location("h3", ROOT / "scripts" / "analyze" / "h3_experiment.py")
    h3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h3)

    out: dict = {}
    for vid, label in JUDGES:
        entry = {}
        for suite, ladder, sel_dir in SUITES:
            scores = ROOT / ladder / f"scores_{vid}.json"
            if not scores.exists():
                continue
            m = h3.rung_metrics(json.loads(scores.read_text()))
            selp = ROOT / sel_dir / "selection_regime.json"
            s = (json.loads(selp.read_text())["per_rung"].get(vid, {})
                 if selp.exists() else {})
            entry[suite] = {
                "near_auroc": m["near_auroc"], "gross_auroc": m["gross_auroc"],
                "easy_acc": s.get("easy_acc"), "hard_acc": s.get("hard_acc"),
                "gain_retained": s.get("gain_retained"), "drop_ci": s.get("drop_ci"),
                "n_near": m["n_near"], "n_gross": m["n_gross"],
            }
        if entry:
            out[label] = entry

    # The task-vs-judge decomposition is the paper's headline effect, so it is
    # regenerated here too rather than transcribed from a terminal scroll.
    tvspec = importlib.util.spec_from_file_location(
        "tv", ROOT / "scripts" / "analyze" / "task_variance.py")
    tv = importlib.util.module_from_spec(tvspec)
    tvspec.loader.exec_module(tv)
    suites = [(s, d) for s, d, _ in SUITES if (ROOT / d).exists()]
    cells, names = tv.build_grid(suites, tv.DEFAULT_JUDGES)
    out["_task_variance"] = tv.decompose(cells, tv.DEFAULT_JUDGES)
    out["_task_names"] = {f"{s}:{t}": n for (s, t), n in names.items()}

    # Resolution is generated separately because its cluster bootstrap is costly.
    # Keep every existing key unchanged and expose the source's scalar summaries.
    resolution_path = ROOT / "results" / "resolution" / "resolution.json"
    resolution = json.loads(resolution_path.read_text())
    per_judge = {}
    for cell in resolution["cells"]:
        collapse = {
            measure: {k: v for k, v in result.items()
                      if k not in ("curves", "bootstrap_differences")}
            for measure, result in cell["collapse"].items()
        }
        per_judge.setdefault(cell["judge"], {})[cell["suite"]] = {
            "r_star": cell["r_star"], "collapse": collapse,
            "cohort": cell["cohort"], "n_inst": cell["n_inst"],
            "task_ids": cell["task_ids"], "p_ok_curve": cell["curves"]["P_ok"],
            "per_task": {task: {"task_name": result["task_name"],
                                 "r_star": result["r_star"]}
                         for task, result in cell["per_task"].items()},
        }
    out["_resolution"] = {
        "source": str(resolution_path.relative_to(ROOT)),
        "metadata": resolution["metadata"], "per_judge": per_judge,
        "loto": {judge: {"suites": result["suites"], "cohort": result["cohort"],
                          "pooled": {m: {k: v for k, v in stat.items()
                                         if k not in ("curves", "bootstrap_differences")}
                                     for m, stat in result["pooled"].items()},
                          "per_suite": {suite: {m: {k: v for k, v in stat.items()
                                                    if k not in ("curves", "bootstrap_differences")}
                                                for m, stat in measures.items()}
                                        for suite, measures in result["per_suite"].items()}}
                 for judge, result in resolution["loto"].items()},
        "repair_in_sample": resolution["repair_in_sample"],
        "legacy_between_task_variance": {
            "source": "results/resolution/legacy_between_task_variance.json",
            "status": resolution["legacy_between_task_variance"]["status"],
        },
    }

    (ROOT / "paper" / "numbers.json").write_text(json.dumps(out, indent=1))
    tvres = out["_task_variance"]
    print(f"wrote paper/numbers.json: {len(out) - 3} judges, "
          f"task variance {tvres['var_task']:.0%} vs judge {tvres['var_judge']:.0%} "
          f"({tvres['task_to_judge_ratio']:.1f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
