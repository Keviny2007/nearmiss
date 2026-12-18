#!/usr/bin/env python3
"""Score the scripted arm and answer H1 against verified predicates (§4.1a).

Same validated readout as the pilot, so the two are directly comparable. The
difference is the x-axis: placement error in metres, with every failure label
confirmed by the simulator rather than inferred from the gripper channel.

Near-miss and gross are defined by displacement bands rather than by
construction, since displacement is what the reader cares about: a near-miss is
a placement a few centimetres off, a gross failure is one that lands nowhere
near the plate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


from nearmiss import ladder, metrics  # noqa: E402
from nearmiss.config import GROSS_MIN_MULT, NEAR_MAX_MULT  # noqa: E402


def warmup_cuda() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.zeros(1, device="cuda")
        print(f"cuda warm: {torch.cuda.get_device_name(0)}", flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/scripted/libero_spatial"))
    p.add_argument("--variant", default="qwen25vl_7b_zs")
    p.add_argument("--prompt", default=None)
    p.add_argument("--out", type=Path, default=Path("results/scripted"))
    args = p.parse_args()

    warmup_cuda()

    index = json.loads((args.data / "index.json").read_text())
    print(f"{len(index)} trajectories: "
          f"{sum(1 for x in index if x['condition']=='S')} S, "
          f"{sum(1 for x in index if x['condition']=='F')} verified failures", flush=True)

    variants = {v.variant_id: v for v in ladder.default_ladder()}
    rung = variants[args.variant]
    if args.prompt:
        rung = type(rung)(**{**rung.__dict__, "prompt": args.prompt,
                             "variant_id": f"{rung.variant_id}_{args.prompt}"})

    from nearmiss.scoring import build

    scorer = build(rung)
    print(f"scoring with {rung.variant_id}", flush=True)

    rows = []
    for i, rec in enumerate(index):
        frames = np.load(args.data / f"{rec['traj_id']}.npz")["frames"]
        score, raw = scorer.score_episode(frames, rec["task"])
        rows.append({**rec, "score": float(score), "raw": raw})
        if (i + 1) % 25 == 0 or i + 1 == len(index):
            print(f"  {i+1}/{len(index)}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"scores_{rung.variant_id}.json").write_text(json.dumps(rows, indent=1))

    summary = analyze(rows, rung.variant_id)
    (args.out / f"summary_{rung.variant_id}.json").write_text(json.dumps(summary, indent=2))
    print("\n" + json.dumps({k: v for k, v in summary.items() if k != "by_band"}, indent=2))
    print("\nby displacement band:")
    for b, v in summary["by_band"].items():
        print(f"  {b:>14}  n={v['n']:>4}  mean_score={v['mean_score']:.3f}  auroc={v['auroc']:.3f}")
    return 0


def analyze(rows: list[dict], variant_id: str) -> dict:
    """Paired over instances — the demo is the independent unit, not the clip."""
    S = {(r["task_id"], r["demo"]): r["score"] for r in rows if r["condition"] == "S"}
    F = [r for r in rows if r["condition"] == "F" and (r["task_id"], r["demo"]) in S]

    def pool(lo, hi, keys=None, field="boundary_multiple"):
        s, f = [], []
        for r in F:
            k = (r["task_id"], r["demo"])
            if keys is not None and k not in keys:
                continue
            if lo <= r.get(field, 0.0) < hi:
                s.append(S[k])
                f.append(r["score"])
        return np.array(s), np.array(f)

    instances = sorted({(r["task_id"], r["demo"]) for r in F})

    def cluster_bootstrap(fn, n_boot=4000, seed=0):
        rng = np.random.default_rng(seed)
        point = fn(set(instances))
        boots = []
        for _ in range(n_boot):
            draw = [instances[i] for i in rng.integers(0, len(instances), len(instances))]
            v = fn(set(draw))
            if np.isfinite(v):
                boots.append(v)
        if not boots:
            return point, float("nan"), float("nan")
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return point, float(lo), float(hi)

    auc_n, lo_n, hi_n = cluster_bootstrap(lambda k: metrics.auroc(*pool(0.0, NEAR_MAX_MULT + 1e-9, k)))
    auc_g, lo_g, hi_g = cluster_bootstrap(lambda k: metrics.auroc(*pool(GROSS_MIN_MULT, 99.0, k)))
    gap, glo, ghi = cluster_bootstrap(
        lambda k: metrics.auroc(*pool(GROSS_MIN_MULT, 99.0, k))
        - metrics.auroc(*pool(0.0, NEAR_MAX_MULT + 1e-9, k)),
        seed=2,
    )

    bands = {}
    for lo, hi in [(1.0, 1.1), (1.1, 1.3), (1.3, 1.6), (1.6, 2.2), (2.2, 3.2), (3.2, 99.0)]:
        s, f = pool(lo, hi)
        if len(f) >= 5:
            sel = [r for r in F if lo <= r.get("boundary_multiple", 0) < hi]
            off = [r["target_offset_m"] for r in sel if r.get("target_offset_m") is not None]
            bands[f"x{lo:.1f}-{hi:.1f}"] = {
                "n": len(f),
                # Physical axis: how far the object ended up from its goal.
                "median_offset_cm": float(np.median(off) * 100) if off else None,
                "median_ee_displacement_m": float(np.median([r["displacement_m"] for r in sel])),
                "mean_score": float(f.mean()),
                "auroc": metrics.auroc(s, f),
            }

    masses = [r["raw"]["rating_token_mass"] for r in rows
              if isinstance(r.get("raw"), dict) and "rating_token_mass" in r["raw"]]
    mass = float(np.mean(masses)) if masses else None

    mult = np.array([r.get("boundary_multiple", np.nan) for r in F])
    scores = np.array([r["score"] for r in F])
    slope = metrics.discrimination_slope(mult, scores, knee=NEAR_MAX_MULT)

    verdict = "H1 SUPPORTED" if (glo > 0 and hi_n < 0.75) else "see numbers"
    if mass is not None and mass < 0.20:
        verdict = f"INVALID READOUT ({mass:.1%} mass)"
    elif auc_g < 0.75:
        verdict = f"KILL CRITERION (§6): S-vs-gross only {auc_g:.2f}"

    return {
        "variant": variant_id,
        "n_instances": len(instances),
        "n_failures": len(F),
        "readout": {"rating_token_mass": mass, "valid": None if mass is None else mass >= 0.20},
        "near_band_boundary_mult": [1.0, NEAR_MAX_MULT],
        "gross_band_boundary_mult": [GROSS_MIN_MULT, None],
        "auroc_S_vs_near": {"value": auc_n, "ci95": [lo_n, hi_n]},
        "auroc_S_vs_gross": {"value": auc_g, "ci95": [lo_g, hi_g]},
        "gross_minus_near": {"value": gap, "ci95": [glo, ghi]},
        "discrimination_slope_near_zero": slope.slope,
        "by_band": bands,
        "H1_verdict": verdict,
    }


if __name__ == "__main__":
    raise SystemExit(main())
