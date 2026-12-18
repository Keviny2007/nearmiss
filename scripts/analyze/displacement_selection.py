#!/usr/bin/env python3
"""Does *using* a displacement-reading judge bias selection toward small motions?

§5 argues the judges score visual displacement rather than predicate
satisfaction. That claim is about measurement validity. It also makes a sharper,
falsifiable prediction about deployment, which is what this script tests:

    Among trajectories that ALL genuinely succeed, a judge that scores
    displacement will prefer the ones where the object ended up closest to its
    goal -- even though every one of them satisfied the predicate.

If that holds, best-of-N selection and reward-model data filtering do not merely
mismeasure: they impose a systematic pull toward minimal-motion solutions that
task success cannot justify.

Population. Only `S` (unperturbed verified success) and `P_ok` (perturbed, the
simulator's predicate STILL HOLDS) rows. Every row is a genuine success, so any
systematic preference among them is unjustifiable on completion grounds. The
dose axis is `target_offset_m`, the simulator's horizontal distance from the
manipulated object to its goal body, converted to centimetres.

Two framings, both aggregated with the *instance* -- one (task_id, demo), i.e. a
success and its own perturbed-but-still-successful siblings -- as the unit.

  1. Correlational. Per-instance concordance: over within-instance pairs, the
     probability the judge scores the LESS displaced trajectory higher. 0.5 is
     the null. Computed inside each instance and only then averaged, because a
     pooled correlation is confounded by instance-level score differences: an
     instance whose scene the judge simply likes contributes both a high score
     and its own baseline offset, and pooling lets that between-instance
     covariance masquerade as a within-instance dose-response.

  2. Selection. For each instance with >= 2 successes the judge takes its
     argmax. Random selection from the same pool has expected offset equal to
     the pool mean, so the per-instance contrast is exactly
     (offset of judge's pick) - (mean offset of the pool). Negative means the
     judge systematically picks the smaller motion. Reported in centimetres.
     The analytic random baseline is used rather than a sampled one: it is the
     exact expectation of the sampled version and carries no Monte-Carlo noise.

Confound control. `S` differs from `P_ok` in more than displacement -- its
end-effector path was never perturbed, so a judge penalising "the arm did
something odd after the halfway ramp" would produce the same signature. The
`pok_only` variant drops `S` entirely; there every trajectory is perturbed and
only the magnitude varies. An effect that survives it is about displacement
magnitude rather than about the S/P_ok distinction.

Bootstrap resamples instances, never rows. Rows inside an instance are not
independent -- they share a scene, a demo and a baseline object position.

A null result is a real result here and is reported as one. Nothing in this
script is tuned to produce an effect.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analyze"))

from task_variance import (  # noqa: E402
    DEFAULT_JUDGES,
    DEFAULT_SUITES,
    FUNCTIONAL_MIN,
    SUBSETS,
    overall_auroc,
)

SUCCESS_CONDITIONS = ("S", "P_ok")

# Frozen-encoder baselines, carried as a contrast rather than as judges. Both are
# explicit goal-distance metrics -- a cosine to a goal embedding -- so they are
# the closest thing available to a deliberate displacement reader. If the VLMs
# behave like these, that is the point; if they do not, the effect is not a
# generic property of anything that looks at the final frame.
ENCODER_BASELINES = ["siglip_goal", "dinov2_crop50"]

MIN_INSTANCES = 5  # below this an instance-level bootstrap is not an estimate


def functional_judges(judges=None, suites=None) -> list[str]:
    """Judges clearing FUNCTIONAL_MIN overall AUROC on the single-stage suites.

    Recomputed rather than hardcoded so this script tracks task_variance.py's
    screen if either the threshold or the judge pool moves.
    """
    judges = list(DEFAULT_JUDGES if judges is None else judges)
    names = SUBSETS["single-stage (headline)"]
    suites = suites if suites is not None else [
        (s, d) for s, d in DEFAULT_SUITES if s in names and (ROOT / d).exists()
    ]
    return [j for j in judges if overall_auroc(suites, j) >= FUNCTIONAL_MIN]


def build_instances(rows, pok_only: bool = False) -> dict:
    """(task_id, demo) -> list of (offset_cm, score) for genuine successes.

    Rows with a null `target_offset_m` are dropped: libero_goal and libero_10
    contain tasks whose BDDL object pair could not be resolved, and there is no
    displacement axis for those at all. Dropping them is not a filter on the
    result -- it removes rows that carry no value of the independent variable.
    """
    keep = ("P_ok",) if pok_only else SUCCESS_CONDITIONS
    out = collections.defaultdict(list)
    for r in rows:
        if r["condition"] not in keep:
            continue
        if r.get("target_offset_m") is None or r.get("score") is None:
            continue
        out[(r["task_id"], r["demo"])].append(
            (float(r["target_offset_m"]) * 100.0, float(r["score"]))
        )
    return {k: v for k, v in out.items() if len(v) >= 2}


def instance_concordance(pairs) -> float | None:
    """P(judge scores the less-displaced trajectory higher) inside one instance.

    Ties in score count as half a concordance, which is what makes a judge with
    no resolution at all land exactly on the 0.5 null instead of on an arbitrary
    side of it. Pairs tied on *offset* are dropped: they carry no information
    about the dose axis and would drag every instance toward 0.5.
    """
    num = den = 0.0
    for (o1, s1), (o2, s2) in combinations(pairs, 2):
        if o1 == o2:
            continue
        lo_s, hi_s = (s1, s2) if o1 < o2 else (s2, s1)  # lo_s = less displaced
        num += 1.0 if lo_s > hi_s else (0.5 if lo_s == hi_s else 0.0)
        den += 1.0
    return num / den if den else None


def _rank(x):
    """Average ranks, so score ties do not fabricate a monotone ordering."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def instance_spearman(pairs) -> float | None:
    """Within-instance rank correlation of score against displacement.

    Only for instances with >= 3 trajectories: at n = 2 Spearman is +-1 by
    construction and reports the sign of a single comparison as if it were a
    correlation. The concordance statistic is the one that uses those instances.
    """
    if len(pairs) < 3:
        return None
    o = _rank([p[0] for p in pairs])
    s = _rank([p[1] for p in pairs])
    o, s = o - o.mean(), s - s.mean()
    den = np.sqrt((o**2).sum() * (s**2).sum())
    return float((o * s).sum() / den) if den > 0 else None


def instance_selection_delta(pairs) -> tuple[float, float, float]:
    """(delta_cm, selected_cm, random_cm) for one instance.

    The judge's pick is its argmax score. Score ties are resolved by averaging
    the offsets of the tied trajectories, which is the exact expectation under
    uniform random tie-breaking -- deterministic, and it stops an arbitrary
    stable-sort order from deciding anything. Random selection from the pool has
    expected offset equal to the pool mean.
    """
    off = np.array([p[0] for p in pairs], dtype=float)
    sc = np.array([p[1] for p in pairs], dtype=float)
    sel = float(off[sc == sc.max()].mean())
    rnd = float(off.mean())
    return sel - rnd, sel, rnd


def instance_floor(pairs) -> float:
    """The most negative delta any selector could achieve on this instance.

    An oracle that always took the least-displaced trajectory. Reporting the
    judge's delta against this says whether -0.3 cm is most of the available
    pull or a sliver of it, which a raw centimetre figure cannot.
    """
    off = np.array([p[0] for p in pairs], dtype=float)
    return float(off.min() - off.mean())


def bootstrap_mean(values, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0):
    """(point, lo, hi) for the mean, resampling the supplied units.

    Callers pass one value per INSTANCE, which is what makes this a bootstrap
    over instances. Rows within an instance share a scene, a demo and a baseline
    object position, so resampling rows would understate the interval.
    """
    v = np.asarray([x for x in values if x is not None], dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, v.size, (n_boot, v.size))].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(v.mean()), float(lo), float(hi), int(v.size)


def analyse(rows, pok_only: bool = False, n_boot: int = 5000, seed: int = 0,
            instances=None) -> dict:
    """Both framings over one (suite, judge) score file.

    `instances` overrides the population, which is how the pooled single-stage
    figure is built: instances from several suites, still one bootstrap unit
    each, rather than an average of per-suite averages that would give a suite
    with 11 instances the same weight as one with 54.
    """
    inst = build_instances(rows, pok_only=pok_only) if instances is None else instances
    keys = sorted(inst)
    conc = [instance_concordance(inst[k]) for k in keys]
    spear = [instance_spearman(inst[k]) for k in keys]
    deltas, sels, rnds, floors = [], [], [], []
    for k in keys:
        d, s, r = instance_selection_delta(inst[k])
        deltas.append(d)
        sels.append(s)
        rnds.append(r)
        floors.append(instance_floor(inst[k]))

    c, clo, chi, cn = bootstrap_mean(conc, n_boot, seed=seed)
    s, slo, shi, sn = bootstrap_mean(spear, n_boot, seed=seed + 1)
    d, dlo, dhi, dn = bootstrap_mean(deltas, n_boot, seed=seed + 2)
    return {
        "n_instances": len(keys),
        "n_trajectories": int(sum(len(v) for v in inst.values())),
        "concordance": {"point": c, "lo": clo, "hi": chi, "n_instances": cn},
        "spearman": {"point": s, "lo": slo, "hi": shi, "n_instances": sn},
        "selection": {
            "delta_cm": d, "lo": dlo, "hi": dhi, "n_instances": dn,
            "selected_cm": float(np.mean(sels)) if sels else float("nan"),
            "random_cm": float(np.mean(rnds)) if rnds else float("nan"),
            "oracle_min_delta_cm": float(np.mean(floors)) if floors else float("nan"),
            "frac_of_oracle": (float(d / np.mean(floors))
                               if floors and np.mean(floors) != 0 else float("nan")),
        },
    }


def sig(lo, hi, null) -> str:
    """Interval-based verdict marker. Nothing here is a p-value."""
    if not np.isfinite(lo) or not np.isfinite(hi):
        return " "
    if lo > null:
        return "+"
    if hi < null:
        return "-"
    return " "


def descriptives(rows) -> dict:
    """Confound probes: how do S and P_ok differ apart from displacement?"""
    ok = [r for r in rows if r["condition"] in SUCCESS_CONDITIONS
          and r.get("target_offset_m") is not None]
    out = {}
    for cond in SUCCESS_CONDITIONS:
        v = [r["target_offset_m"] * 100 for r in ok if r["condition"] == cond]
        sc = [r["score"] for r in ok if r["condition"] == cond]
        if v:
            out[cond] = {"n": len(v), "mean_offset_cm": float(np.mean(v)),
                         "mean_score": float(np.mean(sc))}
    # Within-instance: is S actually the least-displaced trajectory? If not, the
    # displacement axis and the "was it perturbed at all" axis are not aligned,
    # and that is worth knowing before reading any of the above as displacement.
    inst = collections.defaultdict(list)
    for r in ok:
        inst[(r["task_id"], r["demo"])].append(r)
    is_min, s_beats = [], []
    for v in inst.values():
        if len(v) < 2:
            continue
        srow = [r for r in v if r["condition"] == "S"]
        if not srow:
            continue
        s = srow[0]
        offs = [r["target_offset_m"] for r in v]
        is_min.append(s["target_offset_m"] == min(offs))
        others = [r for r in v if r is not s]
        s_beats.append(np.mean([s["score"] > r["score"] for r in others]))
    if is_min:
        out["S_is_least_displaced_frac"] = float(np.mean(is_min))
        out["S_outscores_siblings_frac"] = float(np.mean(s_beats))
        out["n_instances_with_S"] = len(is_min)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results" / "displacement_selection.json")
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    judges = functional_judges()
    print(f"functional judges ({len(judges)}): {', '.join(judges)}")
    print(f"encoder baselines (contrast): {', '.join(ENCODER_BASELINES)}\n")
    all_judges = judges + ENCODER_BASELINES

    res = {"functional_judges": judges, "encoder_baselines": ENCODER_BASELINES,
           "suites": {}}

    for variant, label in [(False, "S + P_ok"), (True, "P_ok only")]:
        print("=" * 96)
        print(f"POPULATION: {label}   (every trajectory is a verified success)")
        print("=" * 96)
        for suite, d in DEFAULT_SUITES:
            sdir = ROOT / d
            if not sdir.exists():
                continue
            head = False
            for judge in all_judges:
                path = sdir / f"scores_{judge}.json"
                if not path.exists():
                    continue
                rows = json.loads(path.read_text())
                r = analyse(rows, pok_only=variant, n_boot=args.n_boot, seed=args.seed)
                if r["n_instances"] < MIN_INSTANCES:
                    continue
                if not head:
                    print(f"\n[{suite}]  ({r['n_instances']} instances, "
                          f"{r['n_trajectories']} successful trajectories)")
                    print(f"  {'judge':<20} {'concordance (null .5)':>24}  "
                          f"{'within-inst rho':>22}  {'selection delta (cm)':>26}")
                    head = True
                key = "pok_only" if variant else "all"
                res["suites"].setdefault(suite, {}).setdefault(judge, {})[key] = r
                c, s, sl = r["concordance"], r["spearman"], r["selection"]
                enc = "*" if judge in ENCODER_BASELINES else " "
                print(f" {enc}{judge:<20} "
                      f"{c['point']:.3f} [{c['lo']:.3f},{c['hi']:.3f}]{sig(c['lo'], c['hi'], 0.5)} "
                      f"{s['point']:+.3f} [{s['lo']:+.3f},{s['hi']:+.3f}]{sig(s['lo'], s['hi'], 0.0)} "
                      f"{sl['delta_cm']:+.3f} [{sl['lo']:+.3f},{sl['hi']:+.3f}]{sig(sl['lo'], sl['hi'], 0.0)}")
        print()

    # Pooled headline over the single-stage suites -- the same subset
    # task_variance.py calls its headline, chosen there for being the most
    # conservative and adopted here so the two analyses are not run over
    # different task sets. Instances are pooled, not per-suite means: the suites
    # differ by a factor of five in instance count.
    single = [(s, d) for s, d in DEFAULT_SUITES
              if s in SUBSETS["single-stage (headline)"] and (ROOT / d).exists()]
    res["pooled_single_stage"] = {}
    for variant, label in [(False, "S + P_ok"), (True, "P_ok only")]:
        print("=" * 96)
        print(f"POOLED over single-stage suites (spatial + object + goal) -- {label}")
        print("=" * 96)
        print(f"  {'judge':<20} {'concordance (null .5)':>24}  "
              f"{'within-inst rho':>22}  {'selection delta (cm)':>26}")
        for judge in all_judges:
            pooled = {}
            for suite, d in single:
                path = ROOT / d / f"scores_{judge}.json"
                if not path.exists():
                    continue
                for k, v in build_instances(
                        json.loads(path.read_text()), pok_only=variant).items():
                    pooled[(suite, *k)] = v
            if len(pooled) < MIN_INSTANCES:
                continue
            r = analyse([], pok_only=variant, n_boot=args.n_boot,
                        seed=args.seed, instances=pooled)
            key = "pok_only" if variant else "all"
            res["pooled_single_stage"].setdefault(judge, {})[key] = r
            c, s, sl = r["concordance"], r["spearman"], r["selection"]
            enc = "*" if judge in ENCODER_BASELINES else " "
            print(f" {enc}{judge:<20} "
                  f"{c['point']:.3f} [{c['lo']:.3f},{c['hi']:.3f}]{sig(c['lo'], c['hi'], 0.5)} "
                  f"{s['point']:+.3f} [{s['lo']:+.3f},{s['hi']:+.3f}]{sig(s['lo'], s['hi'], 0.0)} "
                  f"{sl['delta_cm']:+.3f} [{sl['lo']:+.3f},{sl['hi']:+.3f}]{sig(sl['lo'], sl['hi'], 0.0)}"
                  f"   n={r['n_instances']}, pool {sl['random_cm']:.2f} cm, "
                  f"{sl['frac_of_oracle']:.0%} of the oracle-minimum pull "
                  f"({sl['oracle_min_delta_cm']:+.2f} cm)")
        print()

    # Does the bias track conventional judge quality? If the judges that score
    # best by the usual success-vs-failure metric are also the ones most pulled
    # toward small motions, then the bias is not a defect of the weak models --
    # it is what the strong ones learned.
    #
    # Reported with its own confound attached: score ties drag concordance
    # toward 0.5, so a judge with coarse output looks less biased for a reason
    # that has nothing to do with displacement. The tie rate is printed so that
    # reading is available rather than assumed away.
    print("=" * 96)
    print("IS THE BIAS A PROPERTY OF THE BETTER JUDGES? (pooled single-stage, S + P_ok)")
    print("=" * 96)
    qual = {}
    print(f"  {'judge':<20} {'overall AUROC':>13} {'concordance':>12} "
          f"{'delta (cm)':>11} {'tied pairs':>11}")
    for judge in all_judges:
        p = res["pooled_single_stage"].get(judge, {}).get("all")
        if p is None:
            continue
        au = overall_auroc(single, judge)
        tie = tot = 0
        for suite, d in single:
            path = ROOT / d / f"scores_{judge}.json"
            if not path.exists():
                continue
            for v in build_instances(json.loads(path.read_text())).values():
                for (o1, s1), (o2, s2) in combinations(v, 2):
                    if o1 == o2:
                        continue
                    tot += 1
                    tie += s1 == s2
        qual[judge] = {"overall_auroc": au,
                       "concordance": p["concordance"]["point"],
                       "delta_cm": p["selection"]["delta_cm"],
                       "tied_pair_frac": tie / tot if tot else float("nan")}
        enc = "*" if judge in ENCODER_BASELINES else " "
        print(f" {enc}{judge:<20} {au:>13.3f} {p['concordance']['point']:>12.3f} "
              f"{p['selection']['delta_cm']:>+11.3f} {tie / tot if tot else float('nan'):>10.1%}")
    vlm = [j for j in judges if j in qual]
    if len(vlm) >= 4:
        a = _rank([qual[j]["overall_auroc"] for j in vlm])
        c = _rank([qual[j]["concordance"] for j in vlm])
        a, c = a - a.mean(), c - c.mean()
        rho = float((a * c).sum() / np.sqrt((a**2).sum() * (c**2).sum()))
        qual["_spearman_auroc_vs_concordance_vlms"] = rho
        qual["_n_vlms"] = len(vlm)
        print(f"\n  Spearman(overall AUROC, concordance) over the {len(vlm)} VLM judges: "
              f"{rho:+.3f}   -- n is {len(vlm)}, so this is a description of the pool, "
              "not an estimate.")
    res["quality_vs_bias"] = qual
    print()

    print("=" * 96)
    print("CONFOUND PROBES (S vs P_ok, S+P_ok population, judge 7b_binary where present)")
    print("=" * 96)
    res["descriptives"] = {}
    for suite, d in DEFAULT_SUITES:
        path = ROOT / d / "scores_7b_binary.json"
        if not path.exists():
            continue
        desc = descriptives(json.loads(path.read_text()))
        res["descriptives"][suite] = desc
        if "S" in desc and "P_ok" in desc:
            print(f"  [{suite:<16}] S: n={desc['S']['n']:<4} "
                  f"offset {desc['S']['mean_offset_cm']:.2f} cm   |   "
                  f"P_ok: n={desc['P_ok']['n']:<4} "
                  f"offset {desc['P_ok']['mean_offset_cm']:.2f} cm   |   "
                  f"S is least-displaced in "
                  f"{desc.get('S_is_least_displaced_frac', float('nan')):.0%} of instances")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {args.out}")
    print("\n  '+' interval entirely above the null, '-' entirely below, blank straddles it.")
    print("  concordance > 0.5 and selection delta < 0 both mean 'prefers less displaced'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
