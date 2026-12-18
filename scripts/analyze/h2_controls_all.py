#!/usr/bin/env python3
"""The §5 still-successful control, run for every functional judge on every suite.

§5 rests on one class of trajectory: `P_ok` --- perturbed enough that the object
visibly moved, but the simulator's success predicate STILL HOLDS on
re-simulation. A judge reading the predicate must not penalise these. Qwen2.5-VL
does, by +0.027 graded / +0.021 binary. That is one judge on one suite, which is
too thin a base for the paper's central claim, so this script re-runs the same
control across the full (functional judge x suite) grid.

NOTHING HERE IS A NEW ESTIMATOR. Every statistic is computed by importing and
calling `scripts/analyze/h2_experiment.py`; the judge screen is imported from
`scripts/analyze/task_variance.py`. This file is scaffolding: it decides which cells to
run, handles the ways the wider suites differ from `libero_spatial`, and pools.
If an estimator is wrong it is wrong there, and should be fixed there.

Two quantities, and they are not the same thing --- the paper's §5 prose runs
them together, so they are kept apart here.

  CONTROL EFFECT (primary, `h2.ok_penalty`).
  Mean score drop of a still-successful perturbed trajectory against its OWN
  unperturbed success. Both members of the pair satisfy the predicate, so there
  is no outcome contrast to confound: whatever the judge charges here, it charges
  for appearance. This is the estimator behind the paper's +0.027, and it is the
  headline below.

  MATCHED GAP (secondary, `h2.common_support` + `h2.matched_support_gap`).
  The complementary question: at MATCHED displacement, does failing cost extra?
  Here the confound is real and severe --- still-successful placements cluster at
  small displacements and failures at large ones, so a whole-range fit reports a
  step that is only the displacement trend re-entering through the indicator, and
  even a raw within-band mean difference manufactures +0.026 on a simulated pure
  appearance-reader. Hence the band restriction AND the joint regression on
  displacement and the failure indicator, both inherited from h2_experiment.

Wider-suite complications the single-suite run never had to face:

  * `target_offset_m` is null wherever the goal is not object placement
    (`libero_goal`, `libero_10`, `libero_10_trunc` --- open a drawer, turn on a
    stove). The control effect never touches displacement and is unaffected. The
    matched gap needs it, so it is estimated on the displacement-measurable
    subset and the coverage is reported alongside it, never silently.
  * `libero_10` and `libero_10_trunc` are THE SAME 31 instances under two failure
    families. They are not independent, and the pooled bootstrap resamples them
    as one cluster rather than two.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _load(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


# Imported, not reimplemented. The tests assert these are literally the same
# function objects, so a future "quick local copy" of an estimator fails loudly.
h2 = _load("_h2_experiment_reused", ROOT / "scripts" / "analyze" / "h2_experiment.py")
tv = _load("_task_variance_reused", ROOT / "scripts" / "analyze" / "task_variance.py")

SUITES = tv.DEFAULT_SUITES
JUDGES = tv.DEFAULT_JUDGES
SCREEN_SUITES = tv.SUBSETS["single-stage (headline)"]

# Suites sharing an instance universe must resample together in the pooled
# bootstrap. Anything unlisted is its own cluster.
INSTANCE_CLUSTERS = {"libero_10": "libero_10_tasks", "libero_10_trunc": "libero_10_tasks"}


# --------------------------------------------------------------------- loading
def scores_path(directory: str | Path, judge: str) -> Path:
    """`ROOT / dir` unless `dir` is absolute, in which case it wins (pathlib)."""
    return ROOT / directory / f"scores_{judge}.json"


def load_cell(directory: str | Path, judge: str):
    """(S-by-instance, perturbed rows) for one (suite, judge), or None."""
    path = scores_path(directory, judge)
    if not path.exists():
        return None
    rows = json.loads(path.read_text())
    S = {(r["task_id"], r["demo"]): r for r in rows if r["condition"] == "S"}
    perturbed = [r for r in rows
                 if r["condition"] in ("F", "P_ok") and (r["task_id"], r["demo"]) in S]
    if not S or not perturbed:
        return None
    return S, perturbed


def functional_judges(judges=None, screen_suites=None, suites=None):
    """Judges clearing tv.FUNCTIONAL_MIN on pooled overall AUROC.

    Computed, never hardcoded: a judge that cannot separate success from failure
    at all has no predicate reading for the control to be a control ON, and its
    "penalty" is whatever its degenerate score distribution happens to do.
    """
    judges = list(JUDGES if judges is None else judges)
    suites = SUITES if suites is None else suites
    names = SCREEN_SUITES if screen_suites is None else screen_suites
    sub = [(s, d) for s, d in suites if s in names and scores_path(d, judges[0]).parent.exists()]
    aurocs = {j: tv.overall_auroc(sub, j) for j in judges}
    keep = [j for j in judges if aurocs[j] >= tv.FUNCTIONAL_MIN]
    return keep, aurocs


# ------------------------------------------------------------------ estimators
def control_effect(S, perturbed, n_boot=2000, seed=2):
    """The §5 control: mean P_ok score drop, bootstrapped over instances.

    Straight `h2.ok_penalty` under `h2.bootstrap_over_instances`, called exactly
    as h2_experiment's test 2 calls it (whole perturbed set passed in so the
    resampling unit is the instance, not the P_ok row).
    """
    pt, lo, hi = h2.bootstrap_over_instances(
        perturbed, lambda rs: h2.ok_penalty(rs, S), n_boot=n_boot, seed=seed)
    return pt, lo, hi


def with_displacement(perturbed):
    return [r for r in perturbed if r.get("target_offset_m") is not None]


def matched_gap(S, perturbed, n_boot=2000, seed=3):
    """Extra penalty for actually failing, at matched displacement.

    Band from `h2.common_support`, coefficient from `h2.matched_support_gap`.
    The band is fixed on the full sample and held across bootstrap replicates,
    as in h2_experiment. Returns None where no common support exists --- disjoint
    support is reported, not extrapolated across.
    """
    have = with_displacement(perturbed)
    if not have:
        return None
    band = h2.common_support(have)
    if band is None:
        return None
    lo_m, hi_m = band
    n_ok = sum(1 for r in have if r["condition"] == "P_ok" and lo_m <= r["target_offset_m"] <= hi_m)
    n_fa = sum(1 for r in have if r["condition"] == "F" and lo_m <= r["target_offset_m"] <= hi_m)
    pt, lo, hi = h2.bootstrap_over_instances(
        have, lambda rs: h2.matched_support_gap(rs, S, band), n_boot=n_boot, seed=seed)
    return {"band_cm": [lo_m * 100, hi_m * 100], "n_ok_in_band": n_ok, "n_failed_in_band": n_fa,
            "estimate": [pt, lo, hi]}


def drop_vs_displacement(S, perturbed):
    """Diagnostic: among P_ok only, is the drop *graded by how far it moved*?

    Not a headline number. It separates two readings of a positive control
    effect: an appearance reader charges per centimetre (positive slope, small
    intercept), whereas a flat offset at every displacement would point at
    something that is not displacement at all --- scoring noise against a ceiling,
    say. Uses `h2.ols`; needs measured displacement, so it is skipped where the
    goal is not a placement.
    """
    ok = [r for r in with_displacement(perturbed) if r["condition"] == "P_ok"]
    if len(ok) < 10:
        return None
    d = np.array([r["target_offset_m"] * 100 for r in ok], dtype=float)
    if d.std() == 0:
        return None
    drop = np.array([S[(r["task_id"], r["demo"])]["score"] - r["score"] for r in ok], dtype=float)
    coef = h2.ols(drop, d.reshape(-1, 1))
    return {"n": len(ok), "slope_per_cm": float(coef[0]), "intercept": float(coef[1])}


# ---------------------------------------------------------------------- pooling
def _by_instance(rows):
    by = {}
    for r in rows:
        by.setdefault((r["task_id"], r["demo"]), []).append(r)
    return by


def pooled(cells, n_boot=2000, seed=11, clusters=None):
    """Grand mean of the per-cell control effects, with a clustered bootstrap.

    Equal weight per (judge, suite) cell. The resampling unit is the instance,
    and one draw is shared by every judge scoring that suite --- judges see the
    SAME trajectories, so resampling them independently would treat seven views
    of one instance as seven instances and shrink the interval accordingly.
    Suites listed together in `clusters` are resampled jointly for the same
    reason (`libero_10` / `libero_10_trunc` are one set of instances).

    The interval covers instance sampling only. Suite-to-suite heterogeneity is
    NOT in it: five suites is far too few to estimate a suite variance component,
    so the per-cell spread is reported instead and should be read alongside.
    """
    clusters = INSTANCE_CLUSTERS if clusters is None else clusters
    prepared = []
    for (judge, suite), c in cells.items():
        prepared.append({"judge": judge, "suite": suite, "S": c["S"],
                         "by_inst": _by_instance(c["perturbed"]),
                         "cluster": clusters.get(suite, suite)})
    if not prepared:
        return None

    def grand(draws):
        vals = []
        for p in prepared:
            keys = draws[p["cluster"]]
            sample = [r for k in keys if k in p["by_inst"] for r in p["by_inst"][k]]
            v = h2.ok_penalty(sample, p["S"]) if sample else float("nan")
            if np.isfinite(v):
                vals.append(v)
        return float(np.mean(vals)) if vals else float("nan")

    universe = {}
    for p in prepared:
        universe.setdefault(p["cluster"], set()).update(p["by_inst"])
    universe = {c: sorted(k) for c, k in universe.items()}

    point = grand({c: k for c, k in universe.items()})
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        draws = {c: [k[i] for i in rng.integers(0, len(k), len(k))] for c, k in universe.items()}
        v = grand(draws)
        if np.isfinite(v):
            boots.append(v)
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (float("nan"),) * 2)
    return {"estimate": [float(point), float(lo), float(hi)], "n_cells": len(prepared),
            "n_instance_clusters": len(universe)}


# ------------------------------------------------------------------------- main
def run(judges=None, suites=None, n_boot=2000, screen_suites=None):
    suites = SUITES if suites is None else suites
    working, aurocs = functional_judges(judges, screen_suites, suites)
    cells, results = {}, {}
    for judge in working:
        for suite, directory in suites:
            got = load_cell(directory, judge)
            if got is None:
                continue
            S, perturbed = got
            ok = [r for r in perturbed if r["condition"] == "P_ok"]
            if not ok:
                continue
            cells[(judge, suite)] = {"S": S, "perturbed": perturbed}
            pt, lo, hi = control_effect(S, perturbed, n_boot=n_boot)
            results[(judge, suite)] = {
                "judge": judge, "suite": suite,
                "n_pok": len(ok), "n_instances": len(S), "n_perturbed": len(perturbed),
                "n_pok_with_displacement": sum(1 for r in ok if r.get("target_offset_m") is not None),
                "mean_S_score": float(np.mean([s["score"] for s in S.values()])),
                "control_effect": [pt, lo, hi],
                "matched_gap": matched_gap(S, perturbed, n_boot=n_boot),
                "drop_vs_displacement": drop_vs_displacement(S, perturbed),
            }
    return {"functional_judges": working, "screen_auroc": aurocs,
            "cells": results, "_raw": cells}


def sign_counts(results):
    """Positive/negative point estimates and CI exclusions, in each direction."""
    pos = sum(1 for r in results.values() if r["control_effect"][0] > 0)
    neg = sum(1 for r in results.values() if r["control_effect"][0] < 0)
    ci_pos = sum(1 for r in results.values() if r["control_effect"][1] > 0)
    ci_neg = sum(1 for r in results.values() if r["control_effect"][2] < 0)
    return {"n_cells": len(results), "point_positive": pos, "point_negative": neg,
            "ci_excludes_zero_positive": ci_pos, "ci_excludes_zero_negative": ci_neg,
            "ci_includes_zero": len(results) - ci_pos - ci_neg}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results" / "h2_controls_all.json")
    p.add_argument("--n-boot", type=int, default=2000)
    args = p.parse_args()

    out = run(n_boot=args.n_boot)
    results, working = out["cells"], out["functional_judges"]

    print("judge functionality screen (success vs all failures, pooled over "
          f"{', '.join(SCREEN_SUITES)}; threshold {tv.FUNCTIONAL_MIN}):")
    for j, a in out["screen_auroc"].items():
        print(f"  {j:<22} {a:.3f}{'' if j in working else '   <- excluded, at chance'}")
    print(f"\n{len(working)} functional judges x {len(SUITES)} suites\n")

    print("=" * 92)
    print("STILL-SUCCESSFUL CONTROL: mean score drop for a perturbation the predicate survived")
    print("positive = the judge penalises a trajectory that still succeeds")
    print("=" * 92)
    suite_names = [s for s, _ in SUITES]
    print(f"{'judge':<20}{'suite':<18}{'n_P_ok':>7}{'n_inst':>7}{'S mean':>8}   "
          f"{'effect':>8}  {'95% CI':>20}")
    for judge in working:
        for suite in suite_names:
            r = results.get((judge, suite))
            if r is None:
                continue
            pt, lo, hi = r["control_effect"]
            star = " *" if lo > 0 else (" -" if hi < 0 else "  ")
            print(f"{judge:<20}{suite:<18}{r['n_pok']:>7}{r['n_instances']:>7}"
                  f"{r['mean_S_score']:>8.3f}   {pt:>+8.4f}  [{lo:>+7.4f}, {hi:>+7.4f}]{star}")
    print("\n  * = 95% CI excludes zero (judge penalises), - = excludes zero downward")

    counts = sign_counts(results)
    print(f"\n{counts['point_positive']}/{counts['n_cells']} cells positive, "
          f"{counts['point_negative']} negative;  "
          f"{counts['ci_excludes_zero_positive']} with CI excluding zero upward, "
          f"{counts['ci_excludes_zero_negative']} downward.")

    print("\n" + "=" * 92)
    print("POOLED (grand mean over cells; bootstrap resamples instances, shared across judges)")
    print("=" * 92)
    pools = {}
    for label, keep in [("all suites", suite_names),
                        ("single-stage only", SCREEN_SUITES),
                        ("long-horizon only", [s for s in suite_names if s.startswith("libero_10")])]:
        sel = {k: v for k, v in out["_raw"].items() if k[1] in keep}
        if not sel:
            continue
        pr = pooled(sel, n_boot=args.n_boot)
        pools[label] = pr
        pt, lo, hi = pr["estimate"]
        print(f"  {label:<20} {pt:>+8.4f}  [{lo:>+7.4f}, {hi:>+7.4f}]   "
              f"({pr['n_cells']} cells, {pr['n_instance_clusters']} instance clusters)")
    per_judge = {}
    for judge in working:
        sel = {k: v for k, v in out["_raw"].items() if k[0] == judge}
        per_judge[judge] = pooled(sel, n_boot=args.n_boot)
    print("\n  per judge, pooled over its 5 suites:")
    for judge, pr in per_judge.items():
        pt, lo, hi = pr["estimate"]
        flag = " *" if lo > 0 else (" -" if hi < 0 else "")
        print(f"    {judge:<22}{pt:>+8.4f}  [{lo:>+7.4f}, {hi:>+7.4f}]{flag}")

    print("\n" + "=" * 92)
    print("SECONDARY — matched common-support gap: does FAILING cost extra at equal displacement?")
    print("(near zero is the §5 claim: the predicate does not move the score once appearance is held)")
    print("=" * 92)
    print(f"{'judge':<20}{'suite':<18}{'band cm':>14}{'n_ok/n_F':>12}   {'gap':>8}  {'95% CI':>20}")
    for judge in working:
        for suite in suite_names:
            r = results.get((judge, suite))
            if r is None:
                continue
            m = r["matched_gap"]
            if m is None:
                print(f"{judge:<20}{suite:<18}{'no common support':>14}")
                continue
            pt, lo, hi = m["estimate"]
            star = " *" if lo > 0 else (" -" if hi < 0 else "  ")
            b = m["band_cm"]
            print(f"{judge:<20}{suite:<18}{b[0]:>6.1f}-{b[1]:<7.1f}"
                  f"{m['n_ok_in_band']:>5}/{m['n_failed_in_band']:<6}   "
                  f"{pt:>+8.4f}  [{lo:>+7.4f}, {hi:>+7.4f}]{star}")

    payload = {
        "functional_judges": working,
        "screen_auroc": out["screen_auroc"],
        "functional_min": tv.FUNCTIONAL_MIN,
        "n_boot": args.n_boot,
        "cells": [{**v} for v in results.values()],
        "sign_counts": counts,
        "pooled": pools,
        "pooled_per_judge": per_judge,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
