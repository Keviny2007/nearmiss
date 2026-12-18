"""Main-text numbers restricted to the judges shown in Figure 3.

The earlier analyses pooled every configuration we ran, including prompt,
frame and crop variants and judges that appear only in the appendix. The main
text now reports one judge set throughout, the judges of Figure 3. GPT-5.5 is
scored only on LIBERO-Spatial and LIBERO-Object and has no selection or control
runs, so the analyses below cover the other seven, and each judge enters a suite
only if it passes the functionality screen there (gross AUROC >= 0.55).

Everything here is recomputed from committed result files; no judge is re-run.
Output: results/core_judge_set.json
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analyze"))
import task_variance as tv  # noqa: E402

CORE_VLM = ["roboreward8b", "roboreward8b_ours", "topreward_q3vl8",
            "q3vl8_binary", "7b_binary"]
CORE_ENC = ["dinov2_crop50", "siglip_goal"]
CORE = CORE_VLM + CORE_ENC
# Keys into paper/numbers.json, which uses the older slash label for TOPReward.
LABEL = {"roboreward8b": "RoboReward-8B (as released)",
         "roboreward8b_ours": "RoboReward-8B (our prompt)",
         "topreward_q3vl8": "TOPReward / Qwen3-VL-8B", "q3vl8_binary": "Qwen3-VL-8B",
         "7b_binary": "Qwen2.5-VL-7B", "dinov2_crop50": "DINOv2 goal-distance",
         "siglip_goal": "SigLIP goal-distance"}
SEL = {"libero_spatial": "results/selection", "libero_object": "results/selection_object",
       "libero_goal": "results/sel_ladder_libero_goal",
       "libero_10": "results/sel_ladder_libero_10",
       "libero_10_trunc": "results/sel_ladder_libero_10_trunc"}
SCREEN = 0.55


def read(p):
    return json.loads((ROOT / p).read_text())


def functional(numbers, judge, suite):
    return numbers[LABEL[judge]][suite]["gross_auroc"] >= SCREEN


def selection(numbers):
    out = {}
    for suite, d in SEL.items():
        pr = read(f"{d}/selection_regime.json")["per_rung"]
        js = [j for j in CORE if j in pr and functional(numbers, j, suite)]
        g = float(np.mean([pr[j]["easy_acc"] for j in js]))
        n = float(np.mean([pr[j]["hard_acc"] for j in js]))
        out[suite] = {
            "judges": js, "gross": g, "near": n, "kept_of_means": (n - 1 / 3) / (g - 1 / 3),
            "n_significant_loss": sum(pr[j]["drop_ci"][1] < 0 for j in js),
            "per_judge": {j: {k: pr[j][k] for k in ("easy_acc", "hard_acc", "gain_retained",
                                                    "drop_ci")} for j in js}}
    return out


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def encoder_vs_vlm():
    pool = read("results/encoder_vs_vlm_r2.json")["pools"]["libero_10 (geometric)"]
    rows = [s for s in pool["secondary"] if s["vlm"] in CORE_VLM]
    for s, a in zip(rows, holm([s["p"] for s in rows])):
        s["p_holm_core"] = a
    return rows


def screened_selection(numbers):
    """Closer-placement test of displacement_selection.py, pooled only over the
    single-stage suites where each judge passes the screen."""
    import displacement_selection as ds
    single = [(s, d) for s, d in tv.DEFAULT_SUITES
              if s in tv.SUBSETS["single-stage (headline)"] and (ROOT / d).exists()]
    out = {}
    for j in CORE_VLM:
        pooled = {}
        for suite, d in single:
            path = ROOT / d / f"scores_{j}.json"
            if path.exists() and functional(numbers, j, suite):
                for k, v in ds.build_instances(json.loads(path.read_text())).items():
                    pooled[(suite, *k)] = v
        out[j] = ds.analyse([], n_boot=5000, seed=0, instances=pooled)["selection"]
    return out


def h2(res_cells, numbers):
    d = read("results/h2_controls_all.json")
    cells = [c for c in d["cells"] if c["judge"] in CORE_VLM and functional(numbers, c["judge"], c["suite"])]
    eff = [c["control_effect"] for c in cells]
    matched = [c["matched_gap"]["estimate"] for c in cells
               if c.get("matched_gap") and c["matched_gap"].get("estimate")]
    closer = screened_selection(numbers)
    res = {}
    for suite in ("libero_spatial", "libero_object"):
        res[suite] = {c["judge"]: [p["auroc"] for p in c["curves"]["P_ok"] if p["x"] == 0.75][0]
                      for c in res_cells if c["suite"] == suite and c["cohort"] == "original"
                      and c["judge"] in CORE and c.get("passes_screen")}
    return {
        "n_cells": len(cells), "positive": sum(e[0] > 0 for e in eff),
        "significant_positive": sum(e[1] > 0 for e in eff),
        "significant_negative": sum(e[2] < 0 for e in eff),
        "largest": max(((c["judge"], c["suite"], c["control_effect"][0]) for c in cells),
                       key=lambda t: t[2]),
        "object_significant": [c["judge"] for c in cells
                               if c["suite"] == "libero_object" and c["control_effect"][1] > 0],
        "matched_n": len(matched), "matched_sig_positive": sum(m[1] > 0 for m in matched),
        "matched_sig_negative": sum(m[2] < 0 for m in matched),
        "closer_cm": {j: [-v["delta_cm"], -v["hi"], -v["lo"]] for j, v in closer.items()},
        "still_success_auroc_075": res,
    }


def tasks():
    single = [(s, d) for s, d in tv.DEFAULT_SUITES
              if s in tv.SUBSETS["single-stage (headline)"] and (ROOT / d).exists()]
    cells, names = tv.build_grid(single, CORE)
    res = tv.decompose(cells, CORE)
    sens = {}
    for label, ss in tv.SUBSETS.items():
        sub = [(s, d) for s, d in tv.DEFAULT_SUITES if s in ss and (ROOT / d).exists()]
        c, _ = tv.build_grid(sub, CORE)
        sens[label] = tv.decompose(c, CORE)["task_to_judge_ratio"]
    for label, pool in (("VLM judges only", CORE_VLM),
                        ("Qwen-derived only", ["topreward_q3vl8", "q3vl8_binary", "7b_binary"])):
        c, _ = tv.build_grid(single, pool)
        sens[label] = tv.decompose(c, pool)["task_to_judge_ratio"]
    res["sensitivity"] = sens
    res["task_names"] = {f"{s}:{t}": n for (s, t), n in names.items()}
    res["judges"] = CORE
    return res


def difficulty():
    """Rerun predict_difficulty.py on the same judge pool as the task grid."""
    spec = importlib.util.spec_from_file_location("pd", ROOT / "scripts" / "analyze" / "predict_difficulty.py")
    pd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pd)
    tv.DEFAULT_JUDGES = CORE
    pd._tv = lambda: tv  # predict_difficulty otherwise reloads task_variance and its full pool
    return pd


def main() -> int:
    numbers = read("paper/numbers.json")
    out = {"judges": CORE, "screen": SCREEN,
           "selection": selection(numbers),
           "encoder_vs_vlm": encoder_vs_vlm(),
           "h2": h2(read("results/resolution/resolution.json")["cells"], numbers),
           "tasks": tasks()}
    (ROOT / "results" / "core_judge_set.json").write_text(json.dumps(out, indent=1))
    old_argv = sys.argv
    sys.argv = ["predict_difficulty.py", "--out", str(ROOT / "results" / "core_difficulty_prediction.json")]
    try:
        difficulty().main()
    finally:
        sys.argv = old_argv
    s = out["selection"]
    for k, v in s.items():
        print(f"{k:16s} n={len(v['judges'])} gross {v['gross']:.3f} near {v['near']:.3f} "
              f"kept {v['kept_of_means']:.0%} sig {v['n_significant_loss']}/{len(v['judges'])}")
    for r in out["encoder_vs_vlm"]:
        print(f"  siglip - {r['vlm']:18s} {r['diff']:+.3f} p {r['p']:.4f} holm {r['p_holm_core']:.4f}")
    h = dict(out["h2"]); print({k: v for k, v in h.items()})
    t = out["tasks"]
    print(f"tasks {t['n_tasks']} judges {t['n_judges']} task sd {t['task_sd']:.3f} judge sd "
          f"{t['judge_sd']:.3f} var task {t['var_task']:.0%} judge {t['var_judge']:.0%} "
          f"ratio {t['task_to_judge_ratio']:.1f}", t["sensitivity"])
    for k, v in sorted(t["task_means"].items(), key=lambda kv: kv[1]):
        print(f"   {v:.3f} {t['task_names'][k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
