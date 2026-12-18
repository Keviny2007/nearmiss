#!/usr/bin/env python3
"""The natural-failure arm's one analysis (PREREGISTRATION.md Amendment 4).

Run once, after the harvest and scoring complete. Everything it decides was
fixed in the amendment before any rollout existed:

  * bands: `nearmiss.natural.band_of` on progress magnitude against the
    instance's bisected truncation boundary (§4); middle band dropped, which
    keeps near and gross disjoint
  * filter: exclusions are read off the index (`progress_excluded`, missing
    boundary), reported per task (§5) — the excluded fraction is itself a
    result, stating what share of a real policy's failures the scripted
    families do not resemble
  * gates: fewer than 15 verified successes or fewer than 20 near-band
    failures pooled → the arm is UNDERPOWERED and **no AUROC is emitted** (§7)
  * estimator: per-judge S-vs-near and S-vs-gross AUROC, bootstrap over
    instances, same judges and readout as the scripted arm (§6)
  * decision rule (§8): compare natural near-miss AUROC against the scripted
    structural arm's on the same ten tasks. Indistinguishable → the finding is
    not an artifact of the perturbation scheme. Materially higher → the
    constructed near-misses were artificially hard, and every near-miss claim
    is rescoped. Materially lower is reported as the finding surviving a
    fortiori. Underpowered → a failed arm, reported as failed.

The secondary displacement cut (§4) bands `target_offset_m` against the
geometric family's boundary on the subset of tasks whose goals place an object;
it is reported alongside the progress bands and never pooled with them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


from nearmiss.metrics import auroc  # noqa: E402
from nearmiss.natural import band_of, bands_from_displacement  # noqa: E402

from nearmiss.config import FUNCTIONAL_MIN, GROSS_MIN_MULT, NEAR_MAX_MULT  # noqa: E402

N_BOOT = 2000
SEED = 0
MIN_SUCCESSES = 15     # Amendment 4 §7
MIN_NEAR = 20
# The natural arm's bands are multiples of the same per-instance boundary as the
# scripted arm's, so the two arms are banded in one currency.


def natural_band(rec: dict) -> str | None:
    """Band one natural rollout, or None with the reason recorded by the index.

    Successes are not banded. Failures band only if progress was computable and
    the instance has a bisected boundary; `band_of` drops the middle band.
    """
    if rec["success"]:
        return None
    if rec.get("progress_excluded") or rec.get("progress_magnitude") is None:
        return None
    if rec.get("boundary") is None:
        return None
    return band_of(rec["progress_magnitude"], rec["boundary"])


def exclusion_table(index: list[dict]) -> dict:
    """Per-task accounting of why failed rollouts fall out of the analysis (§5)."""
    tasks = sorted({r["task_id"] for r in index})
    table = {}
    for t in tasks:
        fails = [r for r in index if r["task_id"] == t and not r["success"]]
        reasons: dict[str, int] = {}
        for r in fails:
            if r.get("progress_excluded"):
                reasons[r["progress_excluded"]] = reasons.get(r["progress_excluded"], 0) + 1
            elif r.get("boundary") is None:
                reasons["no_boundary"] = reasons.get("no_boundary", 0) + 1
            elif natural_band(r) is None:
                reasons["mid_band"] = reasons.get("mid_band", 0) + 1
        table[t] = {
            "attempts": sum(1 for r in index if r["task_id"] == t),
            "successes": sum(1 for r in index if r["task_id"] == t and r["success"]),
            "failures": len(fails),
            "excluded": reasons,
            "near": sum(1 for r in fails if natural_band(r) == "near"),
            "gross": sum(1 for r in fails if natural_band(r) == "gross"),
        }
    return table


def _boot_auroc(pos: list[tuple], neg: list[tuple], n_boot: int, rng) -> tuple[float, float, float]:
    """AUROC with a bootstrap over instances.

    `pos`/`neg` are (instance, score) pairs. Instances are resampled with
    replacement within each class; every trajectory of a resampled instance
    enters. In the natural arm each instance carries exactly one trajectory, so
    this reduces to a case bootstrap; in the scripted arm it is the cluster
    bootstrap every other analysis in the project uses.
    """
    point = auroc([s for _, s in pos], [s for _, s in neg])
    pi = sorted({i for i, _ in pos})
    ni = sorted({i for i, _ in neg})
    by_pi = {i: [s for j, s in pos if j == i] for i in pi}
    by_ni = {i: [s for j, s in neg if j == i] for i in ni}
    stats = []
    for _ in range(n_boot):
        ps = [s for i in rng.choice(len(pi), len(pi)) for s in by_pi[pi[i]]]
        ns = [s for i in rng.choice(len(ni), len(ni)) for s in by_ni[ni[i]]]
        if ps and ns:
            stats.append(auroc(ps, ns))
    lo, hi = (float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))) \
        if stats else (float("nan"), float("nan"))
    return float(point), lo, hi


def arm_pairs(rows: list[dict], band_fn) -> dict[str, list[tuple]]:
    """Split one judge's score rows into (instance, score) pairs by band."""
    out = {"S": [], "near": [], "gross": []}
    for r in rows:
        inst = (r["task_id"], r["demo"])
        if r["success"]:
            out["S"].append((inst, r["score"]))
        else:
            b = band_fn(r)
            if b in ("near", "gross"):
                out[b].append((inst, r["score"]))
    return out


def scripted_band(rec: dict) -> str | None:
    if rec.get("condition") != "F":
        return None
    m = rec.get("boundary_multiple")
    if m is None:
        return None
    if m <= NEAR_MAX_MULT:
        return "near"
    if m >= GROSS_MIN_MULT:
        return "gross"
    return None


def _sb(rec: dict) -> str | None:  # scripted rows: only S is a success
    return scripted_band(rec)


def compare_arms(nat_rows: list[dict], scr_rows: list[dict],
                 n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """One judge: both arms' AUROCs and the preregistered contrast.

    The contrast bootstrap resamples instances independently within each arm —
    the pools share scenes but not trajectories, and the natural arm's
    instance yield differs from the scripted arm's, so a paired resample would
    silently drop instances from whichever arm has more.
    """
    rng = np.random.default_rng(seed)
    nat = arm_pairs(nat_rows, natural_band)
    scr = arm_pairs([{**r, "success": r["condition"] == "S"} for r in scr_rows], _sb)

    out: dict = {}
    for arm, pairs in (("natural", nat), ("scripted", scr)):
        for band in ("near", "gross"):
            if pairs["S"] and pairs[band]:
                pt, lo, hi = _boot_auroc(pairs["S"], pairs[band], n_boot, rng)
            else:
                pt = lo = hi = float("nan")
            out[f"{arm}_{band}"] = {"auroc": pt, "ci": [lo, hi],
                                    "n_pos": len(pairs["S"]), "n_neg": len(pairs[band])}

    # The §8 contrast: natural near minus scripted near.
    diffs = []
    for _ in range(n_boot):
        vals = []
        for pairs in (nat, scr):
            pi = sorted({i for i, _ in pairs["S"]})
            ni = sorted({i for i, _ in pairs["near"]})
            if not pi or not ni:
                vals.append(float("nan"))
                continue
            by_p = {i: [s for j, s in pairs["S"] if j == i] for i in pi}
            by_n = {i: [s for j, s in pairs["near"] if j == i] for i in ni}
            ps = [s for i in rng.choice(len(pi), len(pi)) for s in by_p[pi[i]]]
            ns = [s for i in rng.choice(len(ni), len(ni)) for s in by_n[ni[i]]]
            vals.append(auroc(ps, ns))
        if not any(np.isnan(v) for v in vals):
            diffs.append(vals[0] - vals[1])
    if diffs:
        d_lo, d_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
        point = out["natural_near"]["auroc"] - out["scripted_near"]["auroc"]
        if d_lo > 0:
            verdict = "natural_easier"   # constructed near-misses were artificially hard
        elif d_hi < 0:
            verdict = "natural_harder"   # the finding survives a fortiori
        else:
            verdict = "indistinguishable"
        out["near_contrast"] = {"diff": float(point), "ci": [d_lo, d_hi], "verdict": verdict}
    else:
        out["near_contrast"] = {"diff": float("nan"), "ci": [float("nan")] * 2,
                                "verdict": "not_estimable"}
    return out


def displacement_cut(index: list[dict], geo_boundaries: dict[tuple, float]) -> dict:
    """Secondary robustness cut (§4): band on object-to-goal displacement.

    Only failures whose task places an object (target_offset_m measurable) and
    whose instance has a geometric boundary participate. Reported alongside the
    progress bands, never pooled with them.
    """
    n_meas, bands = 0, {"near": 0, "gross": 0, "mid": 0}
    ids = {"near": [], "gross": []}
    for r in index:
        if r["success"] or r.get("target_offset_m") is None:
            continue
        b_m = geo_boundaries.get((r["task_id"], r["demo"]))
        if b_m is None:
            continue
        n_meas += 1
        band = bands_from_displacement(r["target_offset_m"], b_m)
        if band is None:
            bands["mid"] += 1
        else:
            bands[band] += 1
            ids[band].append(r["traj_id"])
    return {"n_measurable_failures": n_meas, "counts": bands, "ids": ids}


def main() -> int:
    p = argparse.ArgumentParser()
    # Both arms accept several directories and pool them (Amendment 5 §3):
    # rounds of the natural arm, and the scripted structural pools whose
    # instances pair with them. Round 1 alone is the single-directory call
    # already on record in results/natural_arm.json.
    p.add_argument("--natural", type=Path, nargs="+", default=[Path("results/natural_10")])
    p.add_argument("--scripted-scores", type=Path, nargs="+",
                   default=[Path("results/ladder_10_trunc_r2")])
    p.add_argument("--out", type=Path, default=Path("results/natural_arm.json"))
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    args = p.parse_args()

    index = [r for d in args.natural for r in json.loads((d / "index.json").read_text())]
    table = exclusion_table(index)

    n_succ = sum(1 for r in index if r["success"])
    n_near = sum(1 for r in index if natural_band(r) == "near")
    n_gross = sum(1 for r in index if natural_band(r) == "gross")
    n_fail = sum(1 for r in index if not r["success"])

    result: dict = {
        "policy": index[0].get("policy") if index else None,
        "attempts": len(index),
        "successes": n_succ,
        "failures": n_fail,
        "near": n_near,
        "gross": n_gross,
        "per_task": table,
        "gates": {
            "min_successes": MIN_SUCCESSES, "min_near": MIN_NEAR,
            "successes_ok": n_succ >= MIN_SUCCESSES, "near_ok": n_near >= MIN_NEAR,
        },
    }

    print(f"natural arm: {len(index)} attempts, {n_succ} successes, {n_fail} failures "
          f"({n_near} near, {n_gross} gross after banding)")
    for t, row in table.items():
        print(f"  task {t}: {row['attempts']} att, {row['successes']} S, "
              f"{row['near']} near, {row['gross']} gross, excluded {row['excluded'] or '{}'}")

    if not (result["gates"]["successes_ok"] and result["gates"]["near_ok"]):
        # Amendment 4 §7/§8: the arm is reported as failed; no AUROC is quoted.
        result["verdict"] = "UNDERPOWERED"
        args.out.write_text(json.dumps(result, indent=1))
        print(f"\nARM UNDERPOWERED (gates: {result['gates']}) — no AUROC emitted. "
              f"-> {args.out}")
        return 0

    geo = {}
    for d in args.natural:
        geo_path = d / "boundaries_geometric.json"
        if geo_path.exists():
            for g in json.loads(geo_path.read_text()):
                geo.setdefault((g["task_id"], g["demo"]), g["boundary"])
    result["displacement_cut"] = displacement_cut(index, geo)

    judge_names = sorted({f.stem.removeprefix("scores_")
                          for d in args.natural for f in d.glob("scores_*.json")})
    judges: dict = {}
    for judge in judge_names:
        nat_rows = [r for d in args.natural if (d / f"scores_{judge}.json").exists()
                    for r in json.loads((d / f"scores_{judge}.json").read_text())]
        scr_rows = [r for d in args.scripted_scores if (d / f"scores_{judge}.json").exists()
                    for r in json.loads((d / f"scores_{judge}.json").read_text())]
        if not scr_rows:
            print(f"  [{judge}] no scripted counterpart — natural-only, no contrast")
        judges[judge] = compare_arms(nat_rows, scr_rows, n_boot=args.n_boot)
        # The §4.2 screen, on each arm's own gross band.
        for arm in ("natural", "scripted"):
            g = judges[judge][f"{arm}_gross"]["auroc"]
            judges[judge][f"{arm}_functional"] = bool(g == g and g >= FUNCTIONAL_MIN)

    result["judges"] = judges
    verdicts = [j["near_contrast"]["verdict"] for j in judges.values()
                if j.get("scripted_functional")]
    result["functional_judge_verdicts"] = {v: verdicts.count(v) for v in sorted(set(verdicts))}
    result["verdict"] = "POWERED"

    args.out.write_text(json.dumps(result, indent=1))

    print(f"\n{'judge':<20} {'nat near':>18} {'nat gross':>10} {'scr near':>10} "
          f"{'contrast':>22} verdict")
    for judge, j in sorted(judges.items()):
        nn, ng, sn, c = (j["natural_near"], j["natural_gross"],
                         j["scripted_near"], j["near_contrast"])
        flag = "" if j.get("scripted_functional") else "  [screened out]"
        print(f"{judge:<20} {nn['auroc']:.3f} [{nn['ci'][0]:.2f},{nn['ci'][1]:.2f}]"
              f" {ng['auroc']:>9.3f} {sn['auroc']:>9.3f}"
              f" {c['diff']:+.3f} [{c['ci'][0]:+.2f},{c['ci'][1]:+.2f}]"
              f" {c['verdict']}{flag}")
    print(f"\nfunctional-judge verdicts: {result['functional_judge_verdicts']}")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
