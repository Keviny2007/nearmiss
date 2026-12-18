#!/usr/bin/env python3
"""Does near-miss skill add anything beyond what the reported number captures?

A weaker question than H3's double dissociation, and answerable where that one
was not.

H3 asked for two things: near-miss discrimination must predict downstream
usefulness AND the metric the field reports must fail to. The second half is
what needs an extreme ladder — proving a predictor is *flat* requires judges that
are good at near-misses and bad at gross failures, and no such judge exists
among 33 built across scale, prompting, frame budget, resolution, cropping and
goal conditioning.

But the first half does not need that. It only needs judges that **differ on
near-misses while matching on gross failures**: with gross skill held constant,
any downstream difference between them is attributable to near-miss skill. That
is a matched comparison rather than a dissociation, and it is estimable from the
ladder we have.

Two estimators, reported together:

  partial correlation   rho(gain, near | gross), rank-based
  matched pairs         judges within 0.03 gross AUROC of each other and more
                        than 0.05 apart on near — does the one better at
                        near-misses win downstream? Sign test.

**The circularity check is the load-bearing part.** near_auroc and bon_gain are
computed from overlapping trajectories: both use the instance's success, and the
best-of-N pool contains the near band. Some of the correlation is therefore
mechanical rather than evidential. The split-half estimator measures skill on one
half of the instances and downstream usefulness on the *other* half, so the two
share no data at all. Comparing the two answers is what tells you how much of
the headline was real.

What this cannot rule out: matching on gross AUROC does not match on everything
else. Many qualifying pairs compare a 7B VLM against a frozen encoder, which
differ in architecture, calibration and input pathway as well as in near-miss
skill. The result is suggestive, and labelled as such.

Status: post-hoc. Not preregistered, and reported separately from the
preregistered contrast, which remains uninterpretable for the reasons in
PREREGISTRATION amendment 1.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import sys
from math import comb
from pathlib import Path

import numpy as np


GROSS_TOL = 0.03   # "the same" gross-failure skill
NEAR_MIN = 0.05    # "meaningfully different" near-miss skill


def _h3():
    spec = importlib.util.spec_from_file_location(
        "h3m", Path(__file__).resolve().parents[2] / "scripts" / "analyze" / "h3_experiment.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rank(x):
    return np.argsort(np.argsort(np.asarray(x, float))).astype(float)


def residual(y, x):
    X = np.column_stack([np.ones_like(x), x])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def partial_spearman(y, a, b) -> float:
    """Rank correlation of y with a, holding b constant."""
    return float(np.corrcoef(residual(rank(y), rank(b)), residual(rank(a), rank(b)))[0, 1])


def partial_with_ci(y, a, b, n_boot: int = 4000, seed: int = 0):
    y, a, b = map(np.asarray, (y, a, b))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        try:
            v = partial_spearman(y[i], a[i], b[i])
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return partial_spearman(y, a, b), (float(lo), float(hi))


def matched_pairs(per: dict, gross_tol=GROSS_TOL, near_min=NEAR_MIN):
    """Judges matched on gross skill and separated on near skill."""
    out = []
    for x, y in itertools.combinations(sorted(per), 2):
        dg = abs(per[x]["gross_auroc"] - per[y]["gross_auroc"])
        dn = per[x]["near_auroc"] - per[y]["near_auroc"]
        if dg < gross_tol and abs(dn) > near_min:
            better_near = x if dn > 0 else y
            better_gain = x if per[x]["bon_gain"] > per[y]["bon_gain"] else y
            out.append({"a": x, "b": y, "d_gross": dg, "d_near": dn,
                        "agrees": better_near == better_gain})
    return out


def sign_test(agree: int, n: int) -> float:
    """One-sided exact binomial p under a fair coin."""
    return sum(comb(n, k) for k in range(agree, n + 1)) / 2 ** n if n else float("nan")


def split_half(raw: dict, n_splits: int = 40, seed: int = 0, n_boot: int = 200):
    """Skill on one half of the instances, usefulness on the other.

    Removes the mechanical component: with overlapping trajectories, near_auroc
    and bon_gain are partly the same measurement, so a positive partial
    correlation is guaranteed in part by construction.

    Two sources of uncertainty, and they are NOT the same thing:

      `spread_across_splits`  how much the answer moves with which instances are
                              used to measure skill versus usefulness. Every
                              split uses all judges, so this reflects the
                              partition alone.
      `ci`                    a confidence interval, from resampling **judges**
                              within each split and pooling. Judges are the unit
                              of analysis here — the correlation is over judges —
                              so this is the interval that can be read as
                              statistical uncertainty.

    Reporting the first as though it were the second understates uncertainty
    badly: with 33 judges the sampling error over judges dominates, and an
    across-split range can happily exclude zero while the actual interval does
    not. That mistake was made once with these very numbers.
    """
    h3 = _h3()
    insts = sorted({(r["task_id"], r["demo"]) for r in next(iter(raw.values()))})
    point, pooled = [], []
    for rep in range(n_splits):
        rng = np.random.default_rng(seed + rep)
        perm = rng.permutation(len(insts))
        half = len(insts) // 2
        A = {insts[i] for i in perm[:half]}
        B = {insts[i] for i in perm[half:]}
        g, n, x = [], [], []
        for rows in raw.values():
            sk = h3.rung_metrics([r for r in rows if (r["task_id"], r["demo"]) in A])
            us = h3.rung_metrics([r for r in rows if (r["task_id"], r["demo"]) in B])
            if sk["score_sd"] < 1e-6 or not np.isfinite(sk["near_auroc"]):
                continue
            n.append(sk["near_auroc"]); x.append(sk["gross_auroc"]); g.append(us["bon_gain"])
        g, n, x = map(np.asarray, (g, n, x))
        v = partial_spearman(g, n, x)
        if np.isfinite(v):
            point.append(v)
        # Resample judges inside this split.
        br = np.random.default_rng(10_000 + seed + rep)
        for _ in range(n_boot):
            i = br.integers(0, len(g), len(g))
            try:
                b = partial_spearman(g[i], n[i], x[i])
            except np.linalg.LinAlgError:
                continue
            if np.isfinite(b):
                pooled.append(b)
    point, pooled = np.array(point), np.array(pooled)
    return {
        "median": float(np.median(point)),
        "spread_across_splits": [float(np.percentile(point, 2.5)),
                                 float(np.percentile(point, 97.5))],
        "ci": [float(np.percentile(pooled, 2.5)), float(np.percentile(pooled, 97.5))],
        "frac_positive": float((point > 0).mean()),
        "frac_boot_positive": float((pooled > 0).mean()),
        "n_splits": len(point),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=Path("results/ladder"))
    p.add_argument("--out", type=Path, default=Path("results/near_contribution"))
    p.add_argument("--splits", type=int, default=40)
    args = p.parse_args()

    h3 = _h3()
    raw = {f.stem.replace("scores_", ""): json.loads(f.read_text())
           for f in sorted(args.dir.glob("scores_*.json"))}
    if not raw:
        raise SystemExit(f"no scores_*.json in {args.dir}")
    per = {v: h3.rung_metrics(rows) for v, rows in raw.items()}
    per = {v: m for v, m in per.items()
           if m["score_sd"] > 1e-6 and np.isfinite(m["near_auroc"])}

    gain = [m["bon_gain"] for m in per.values()]
    near = [m["near_auroc"] for m in per.values()]
    gross = [m["gross_auroc"] for m in per.values()]

    pn, cin = partial_with_ci(gain, near, gross)
    pg, cig = partial_with_ci(gain, gross, near)

    print("=" * 72)
    print("Does near-miss skill contribute beyond gross-failure skill?")
    print("=" * 72)
    print(f"  judges                                      {len(per)}")
    print(f"  partial rho(gain, NEAR  | gross constant)   {pn:+.3f}  "
          f"CI [{cin[0]:+.3f}, {cin[1]:+.3f}]")
    print(f"  partial rho(gain, GROSS | near constant)    {pg:+.3f}  "
          f"CI [{cig[0]:+.3f}, {cig[1]:+.3f}]")
    print("\n  Both being positive means this is a contribution claim, not a")
    print("  dissociation: gross-failure skill independently predicts too.")

    mp = matched_pairs(per)
    agree = sum(1 for m in mp if m["agrees"])
    print(f"\n  matched pairs (|d gross| < {GROSS_TOL}, |d near| > {NEAR_MIN}): {len(mp)}")
    print(f"  better at near-misses is also better downstream: {agree}/{len(mp)}")
    print(f"  one-sided sign test p = {sign_test(agree, len(mp)):.4f}")

    sh = split_half(raw, n_splits=args.splits)
    print(f"\n  SPLIT-HALF (skill and usefulness on disjoint instances, "
          f"{sh['n_splits']} splits)")
    print(f"  partial rho(gain, near | gross)      {sh['median']:+.3f}")
    print(f"  95% CI (resampling judges)           [{sh['ci'][0]:+.3f}, {sh['ci'][1]:+.3f}]"
          f"   <- the statistical interval")
    print(f"  range across data partitions         [{sh['spread_across_splits'][0]:+.3f}, "
          f"{sh['spread_across_splits'][1]:+.3f}]   <- NOT a CI; partition sensitivity only")
    print(f"  splits above zero {sh['frac_positive']:.0%} | bootstrap draws above zero "
          f"{sh['frac_boot_positive']:.0%}")
    shrink = 1 - sh["median"] / pn if pn else float("nan")
    print(f"\n  {shrink:.0%} of the overlapping-data estimate was mechanical "
          "(shared trajectories).")
    verdict = ("supporting evidence only — the CI covers zero"
               if sh["ci"][0] <= 0 <= sh["ci"][1] else
               "the CI excludes zero on disjoint data")
    print(f"  Verdict: {verdict}.")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "near_contribution.json").write_text(json.dumps({
        "n_judges": len(per),
        "partial_near_given_gross": pn, "ci_near": list(cin),
        "partial_gross_given_near": pg, "ci_gross": list(cig),
        "matched_pairs": mp, "n_pairs": len(mp), "n_agree": agree,
        "sign_test_p": sign_test(agree, len(mp)),
        "split_half": sh,
        "gross_tol": GROSS_TOL, "near_min": NEAR_MIN,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
