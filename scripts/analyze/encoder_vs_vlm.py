#!/usr/bin/env python3
"""Is a frozen-encoder goal-distance judge actually better than a VLM judge?

The point estimates say yes on the hard suites -- SigLIP reaches 0.762 best-of-3
selection accuracy on `libero_10` against 0.560 for the best VLM. That gap is the
candidate headline for a constructive framing of the paper, so it needs an
interval before anything is written around it. Two reasons it might not survive:

  * `libero_10` has 31 instances. The control in scripts/analyze/selection_regime.py --
    a judge with *identical* planted skill in both bands -- returned -0.103 at 40
    instances from sampling noise alone. A +0.202 point estimate at n=31 is
    inside the regime where that estimator was demonstrably unreliable.
  * "best VLM" and "best encoder" are both chosen by looking at these same
    numbers, which inflates any max-vs-max comparison.

WHAT THIS DOES ABOUT THE SECOND PROBLEM. Every encoder is compared against every
functional VLM individually and all comparisons are reported with a Holm
correction, rather than reporting the winning pair. The headline comparison is
against the *best* VLM on that suite, which is conservative in the right
direction: it gives the VLM its best configuration while the encoder is named in
advance.

ESTIMATOR. Paired on instances, which is the independent unit (PREREGISTRATION
§2). Both judges score the same trajectories, so per-instance win probabilities
are differenced within instance and the bootstrap resamples instances. This is
the same construction as `paired_drop`, with the pairing moved from
band-vs-band to judge-vs-judge; `instance_win_prob` is imported rather than
reimplemented so the two analyses cannot drift apart.

Run --selftest to check the estimator against a planted null and a planted
effect before trusting any number it prints.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

from nearmiss.config import DEFAULT_SUITES as SUITES  # noqa: E402

ENCODERS = ["siglip_goal", "dinov2_crop50", "dinov2_goal"]


def _sr():
    spec = importlib.util.spec_from_file_location(
        "sr", ROOT / "scripts" / "analyze" / "selection_regime.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _tv():
    spec = importlib.util.spec_from_file_location(
        "tv", ROOT / "scripts" / "analyze" / "task_variance.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def near_win_probs(rows, sr) -> dict:
    """{instance: exact win probability} over near-miss distractor pools."""
    pools = sr.instance_pools(rows, 1.0, sr.NEAR_MAX_MULT)
    return {k: sr.instance_win_prob(*v) for k, v in pools.items()}


def paired_judge_diff(rows_a, rows_b, sr, n_boot: int = 5000, seed: int = 0) -> dict:
    """Selection-accuracy difference (a - b) with a paired bootstrap CI."""
    wa, wb = near_win_probs(rows_a, sr), near_win_probs(rows_b, sr)
    shared = sorted(set(wa) & set(wb))
    if len(shared) < 10:
        return {"n_inst": len(shared)}
    a = np.array([wa[k] for k in shared])
    b = np.array([wb[k] for k in shared])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(shared), (n_boot, len(shared)))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # Two-sided bootstrap p: how often the resampled difference crosses zero.
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"n_inst": len(shared), "acc_a": float(a.mean()), "acc_b": float(b.mean()),
            "diff": float(a.mean() - b.mean()), "ci": [float(lo), float(hi)],
            "p": float(min(p, 1.0))}


def holm(pvals):
    idx = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(idx):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(running, 1.0)
    return adj


def selftest(sr) -> int:
    """Plant a null and a known effect; require the estimator to recover both."""
    rng = np.random.default_rng(0)
    ok = True

    def synth(n_inst=31, offset=0.0, seed=0):
        r = np.random.default_rng(seed)
        rows = []
        for i in range(n_inst):
            rows.append({"task_id": i % 6, "demo": i, "condition": "S",
                         "score": float(r.normal(0.6, 0.15) + offset),
                         "boundary_multiple": 0.0})
            for d in range(3):
                rows.append({"task_id": i % 6, "demo": i, "condition": "F",
                             "score": float(r.normal(0.5, 0.15)),
                             "boundary_multiple": 1.2})
        return rows

    # NULL: identical scores compared against themselves must give exactly zero
    # with an interval that is also exactly zero.
    rows = synth()
    res = paired_judge_diff(rows, rows, sr)
    if abs(res["diff"]) > 1e-12 or abs(res["ci"][0]) > 1e-12:
        print(f"  FAIL self-comparison not zero: {res['diff']} {res['ci']}"); ok = False
    else:
        print(f"  ok   self-comparison exactly 0, CI [0, 0]")

    # NULL 2: two independent judges of equal skill. The interval must cover 0.
    a, b = synth(seed=1), synth(seed=2)
    res = paired_judge_diff(a, b, sr)
    if not (res["ci"][0] <= 0 <= res["ci"][1]):
        print(f"  FAIL equal-skill interval excludes 0: {res['ci']}"); ok = False
    else:
        print(f"  ok   equal-skill diff {res['diff']:+.3f}, CI covers 0 "
              f"[{res['ci'][0]:+.3f}, {res['ci'][1]:+.3f}]")

    # PLANTED: judge A's successes score higher, so A must win detectably.
    a = synth(offset=0.35, seed=3)
    b = synth(seed=4)
    res = paired_judge_diff(a, b, sr)
    if not (res["diff"] > 0 and res["ci"][0] > 0):
        print(f"  FAIL planted effect not recovered: {res['diff']} {res['ci']}"); ok = False
    else:
        print(f"  ok   planted effect recovered {res['diff']:+.3f}, "
              f"CI [{res['ci'][0]:+.3f}, {res['ci'][1]:+.3f}]")

    # POWER: at n=31, how large must a true difference be to be detected? This is
    # the number that decides whether the real +0.202 means anything.
    print("\n  power at n=31 (fraction of 200 trials with CI excluding 0):")
    for off in (0.05, 0.10, 0.20, 0.30):
        hits = 0
        for t in range(200):
            r = paired_judge_diff(synth(offset=off, seed=1000 + t),
                                  synth(seed=5000 + t), sr, n_boot=600, seed=t)
            hits += int(r["ci"][0] > 0)
        print(f"    planted success offset {off:.2f} -> detected {hits/200:.0%}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "encoder_vs_vlm.json")
    args = ap.parse_args()

    sr = _sr()
    if args.selftest:
        return selftest(sr)

    tv = _tv()
    single = [(s, d) for s, d in tv.DEFAULT_SUITES
              if s in ("libero_spatial", "libero_object", "libero_goal")
              and (ROOT / d).exists()]
    functional = [j for j in tv.DEFAULT_JUDGES
                  if tv.overall_auroc(single, j) >= tv.FUNCTIONAL_MIN]
    print(f"functional VLM judges: {functional}\n")

    out = {}
    for suite, d in SUITES:
        root = ROOT / d
        if not root.exists():
            continue
        def load(j):
            p = root / f"scores_{j}.json"
            return json.loads(p.read_text()) if p.exists() else None

        vlms = {j: load(j) for j in functional}
        vlms = {j: r for j, r in vlms.items() if r}
        encs = {e: load(e) for e in ENCODERS}
        encs = {e: r for e, r in encs.items() if r}
        if not vlms or not encs:
            continue

        # Best VLM by near-band selection accuracy on this suite. Chosen from the
        # data, which makes the headline comparison conservative for the encoder.
        acc = {j: float(np.mean(list(near_win_probs(r, sr).values())))
               for j, r in vlms.items()}
        best_vlm = max(acc, key=acc.get)

        print(f"=== {suite}   (best VLM: {best_vlm} at {acc[best_vlm]:.3f})")
        rows, pvals = [], []
        for e, er in encs.items():
            for j, jr in vlms.items():
                res = paired_judge_diff(er, jr, sr)
                if "diff" not in res:
                    continue
                res.update({"encoder": e, "vlm": j, "is_headline": j == best_vlm})
                rows.append(res); pvals.append(res["p"])
        if not rows:
            continue
        for r, a in zip(rows, holm(np.array(pvals))):
            r["p_holm"] = float(a)

        for r in sorted(rows, key=lambda x: -x["diff"]):
            mark = "  <== vs best VLM" if r["is_headline"] else ""
            sig = "*" if r["p_holm"] < 0.05 else " "
            print(f"   {r['encoder']:<14} - {r['vlm']:<18} {r['diff']:+.3f}  "
                  f"[{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] p={r['p_holm']:.3f}{sig}"
                  f"  n={r['n_inst']}{mark}")
        out[suite] = {"best_vlm": best_vlm, "comparisons": rows}
        print()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
