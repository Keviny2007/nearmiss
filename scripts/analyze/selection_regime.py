#!/usr/bin/env python3
"""Does the near-miss weakness cost anything downstream? (§4.5, direct form)

H3 asked this as a double dissociation across a ladder of reward models: does
near-miss discrimination predict best-of-N gain while overall accuracy fails to?
Two sweeps established that the question cannot be answered that way. Near-miss
and gross-failure AUROC are collinear across every judge that can be built from
off-the-shelf parts (rho = +0.936 over 17 rungs, +0.819 over 33, +0.953 among
unaided rungs), so the contrast has nothing to estimate. That is a fact about
reward models rather than about the ladder, and no ladder size fixes it.

This measures the consequence directly instead, with no correlation and no
ladder. Best-of-N selection is run twice on the *same* judge over pools with
identical structure — one verified success plus k verified failures — changing
only which regime the failures come from:

    easy pool   distractors at >= 2.5x the predicate boundary (~12 cm off)
    hard pool   distractors at <= 1.35x               (~3 cm off)

Pool size, success count and therefore the random-selection baseline
(1/(1+k)) are identical across the two, so the difference is attributable to
distractor difficulty and nothing else. That matters: the naive comparison —
selection over all failures versus selection over near-misses only — is
confounded, because changing the pool composition changes the random baseline
underneath the gain.

Why this is the question worth asking. The accuracy numbers the field reports
are dominated by the easy regime, since a policy early in training fails
grossly and often. The regime that decides whether a reward model is useful is
the other one: late in post-training the candidates are all nearly right, and
selection has to separate a success from a 3 cm miss. This measures both and
reports the gap.

Statistics: paired bootstrap over instances, which is the independent unit
(PREREGISTRATION §2). The same instance contributes to both pools, so the
pairing is real and an unpaired interval would be needlessly wide.

Status: the best-of-N selection task is preregistered (§4). Splitting it by
distractor regime is a post-hoc analysis, decided after two sweeps showed the
preregistered contrast was not estimable, and is labelled as such throughout.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np


from nearmiss.config import GROSS_MIN_MULT, NEAR_MAX_MULT  # noqa: E402

N_DISTRACT = 2         # both bands must supply this many, so it is set by the smaller


def instance_pools(rows, lo: float, hi: float, n_distract: int = N_DISTRACT):
    """{instance: (success_row, [failure_rows])} for one difficulty band."""
    by = collections.defaultdict(lambda: {"S": None, "D": []})
    for r in rows:
        key = (r["task_id"], r["demo"])
        if r["condition"] == "S":
            by[key]["S"] = r
        elif r["condition"] == "F" and lo <= r.get("boundary_multiple", 0.0) <= hi:
            by[key]["D"].append(r)
    return {k: (v["S"], v["D"]) for k, v in by.items()
            if v["S"] is not None and len(v["D"]) >= n_distract}


def instance_win_prob(success_row, distractors, n_distract: int = N_DISTRACT) -> float:
    """Exact P(the judge's argmax is the success) for one instance.

    Computed over every k-subset of the instance's distractors rather than
    sampled. There are at most C(3, 2) = 3 of them, so the exact value is
    cheaper than a Monte Carlo estimate of it and carries no simulation noise —
    which matters, because the quantity being estimated is a difference of two
    such numbers and sampling error in each would otherwise show up in the
    headline.

    Ties count as 1/(number tied). Without that a judge returning a constant
    score would win or lose by pool order rather than scoring at chance, which
    is what it is.
    """
    s = float(success_row["score"])
    ds = [float(d["score"]) for d in distractors]
    total = 0.0
    subsets = list(combinations(ds, n_distract))
    for sub in subsets:
        mx = max(sub)
        if s > mx:
            total += 1.0
        elif s == mx:
            total += 1.0 / (1 + sum(1 for x in sub if x == mx))
    return total / len(subsets)


def selection_accuracy(pools, n_distract: int = N_DISTRACT, keys=None) -> float:
    """Mean exact win probability over instances."""
    keys = list(pools) if keys is None else list(keys)
    if not keys:
        return float("nan")
    return float(np.mean([instance_win_prob(*pools[k], n_distract) for k in keys]))


def paired_drop(rows, n_boot: int = 2000, seed: int = 0) -> dict:
    """Easy-pool accuracy, hard-pool accuracy, and the paired drop with a CI."""
    easy = instance_pools(rows, GROSS_MIN_MULT, 99.0)
    hard = instance_pools(rows, 1.0, NEAR_MAX_MULT)
    shared = sorted(set(easy) & set(hard))
    if len(shared) < 10:
        return {"n_inst": len(shared)}

    # Per-instance win probabilities, computed once. The bootstrap then only
    # resamples instances — which is the independent unit (PREREGISTRATION §2)
    # and the only thing there is sampling error over.
    pe = np.array([instance_win_prob(*easy[k]) for k in shared])
    ph = np.array([instance_win_prob(*hard[k]) for k in shared])
    a_easy, a_hard = float(pe.mean()), float(ph.mean())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(shared), (n_boot, len(shared)))
    # Paired: the same resampled instances enter both arms, so the interval is
    # about the difference rather than about the two accuracies separately.
    drops = ph[idx].mean(axis=1) - pe[idx].mean(axis=1)
    lo, hi = np.percentile(drops, [2.5, 97.5])
    base = 1.0 / (1 + N_DISTRACT)
    return {
        "n_inst": len(shared),
        "easy_acc": a_easy, "hard_acc": a_hard,
        "random_baseline": base,
        "easy_gain": a_easy - base, "hard_gain": a_hard - base,
        # How much of the judge's advantage over random survives the move from
        # the reported regime to the deployed one. This is the headline number.
        #
        # Undefined when the judge has no advantage to lose. A ratio whose
        # denominator is near zero explodes: RoboReward-8B on libero_spatial sits
        # at 0.35 against a 0.333 baseline — it does not work on that suite at all
        # — and reported "2100% retained", which reads as a spectacular result and
        # means nothing. Requiring a real advantage first makes it nan instead.
        "gain_retained": ((a_hard - base) / (a_easy - base)) if a_easy >= 0.5
                         else float("nan"),
        "drop": a_hard - a_easy, "drop_ci": [float(lo), float(hi)],
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=Path("results/ladder"))
    p.add_argument("--out", type=Path, default=Path("results/selection"))
    args = p.parse_args()

    files = sorted(args.dir.glob("scores_*.json"))
    if not files:
        raise SystemExit(f"no scores_*.json in {args.dir}")

    out = {}
    print(f"{'rung':<24}{'easy':>8}{'hard':>8}{'drop':>9}{'95% CI':>20}{'gain kept':>11}")
    print("-" * 80)
    rows_for_sort = []
    for f in files:
        vid = f.stem.replace("scores_", "")
        res = paired_drop(json.loads(f.read_text()))
        if "easy_acc" not in res:
            print(f"{vid:<24}  too few shared instances ({res['n_inst']})")
            continue
        out[vid] = res
        rows_for_sort.append((vid, res))

    for vid, r in sorted(rows_for_sort, key=lambda kv: -kv[1]["easy_acc"]):
        ci = f"[{r['drop_ci'][0]:+.3f}, {r['drop_ci'][1]:+.3f}]"
        kept = "n/a" if not np.isfinite(r["gain_retained"]) else f"{r['gain_retained']:.0%}"
        print(f"{vid:<24}{r['easy_acc']:>8.3f}{r['hard_acc']:>8.3f}"
              f"{r['drop']:>9.3f}{ci:>20}{kept:>11}")

    base = 1.0 / (1 + N_DISTRACT)
    print(f"\nrandom-selection baseline is {base:.3f} in BOTH pools by construction "
          f"(1 success + {N_DISTRACT} failures)")

    strong = {v: r for v, r in out.items() if r["easy_acc"] >= 0.7}
    if strong:
        drops = np.array([r["drop"] for r in strong.values()])
        kept = np.array([r["gain_retained"] for r in strong.values()])
        neg = sum(1 for r in strong.values() if r["drop_ci"][1] < 0)
        print(f"\nAmong the {len(strong)} judges that actually work in the easy regime "
              f"(easy accuracy >= 0.70):")
        print(f"  mean drop moving to the near-miss regime   {drops.mean():+.3f} "
              f"(range {drops.min():+.3f} to {drops.max():+.3f})")
        print(f"  mean fraction of advantage-over-random kept {np.nanmean(kept):.0%}")
        print(f"  drops whose 95% CI excludes zero            {neg}/{len(strong)}")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection_regime.json").write_text(json.dumps(
        {"per_rung": out, "n_distract": N_DISTRACT, "random_baseline": base,
         "near_max_mult": NEAR_MAX_MULT, "gross_min_mult": GROSS_MIN_MULT}, indent=2))
    plot(out, args.out / "selection_regime.png")
    return 0


def plot(out, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    items = sorted(out.items(), key=lambda kv: -kv[1]["easy_acc"])[:16]
    labels = [v for v, _ in items]
    easy = [r["easy_acc"] for _, r in items]
    hard = [r["hard_acc"] for _, r in items]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.5, 6.2), dpi=160)
    ax.hlines(y, hard, easy, color="#bbbbbb", lw=2, zorder=1)
    ax.scatter(easy, y, s=42, color="#1f4e79", zorder=2, label="gross-failure distractors")
    ax.scatter(hard, y, s=42, color="#c62828", zorder=2, label="near-miss distractors")
    ax.axvline(1 / (1 + N_DISTRACT), ls="--", color="#666", lw=1)
    ax.text(1 / (1 + N_DISTRACT), len(labels) - 0.3, "  random", color="#666", fontsize=8, va="top")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("best-of-3 selection accuracy (1 verified success + 2 verified failures)")
    ax.set_title("Selection works in the regime that is reported,\n"
                 "and degrades in the regime that is deployed", fontsize=11)
    ax.legend(fontsize=8, loc="lower right"); ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(path)
    print(f"figure -> {path}")


if __name__ == "__main__":
    raise SystemExit(main())
