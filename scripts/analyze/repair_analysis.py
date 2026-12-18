#!/usr/bin/env python3
"""The repair's one analysis (Amendment 6 §5-7), written before its data.

Committed before the first tuned-judge score file existed, so the held-out
filter, the paired bootstrap, and the decision rules could not have been
shaped by a peek. Run once per condition after scoring completes.

  * held-out tasks (Amendment 6 §2): spatial {4}, goal {1,4,7}, libero_10
    {1,4,7}; `libero_object` is transfer, never pooled with them
  * primary: tuned-minus-base near AUROC on pooled held-out tasks, paired
    instance bootstrap, CI excluding zero
  * the dissociation (the H3 completion) is claimed only if additionally
    (near delta - gross delta) excludes zero
  * secondary: the same on libero_object, and near-regime best-of-3
    advantage retained, before and after
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np


from nearmiss.config import HELD_OUT, TRANSFER  # noqa: E402
from nearmiss.metrics import auroc  # noqa: E402

N_BOOT = 2000
SEED = 0


def band_of(rec: dict) -> str | None:
    if rec["condition"] == "S":
        return "S"
    if rec["condition"] != "F" or rec.get("boundary_multiple") is None:
        return None
    m = rec["boundary_multiple"]
    return "near" if m <= 1.35 else ("gross" if m >= 2.5 else None)


def by_instance(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        b = band_of(r)
        if b:
            out.setdefault((r.get("suite"), r["task_id"], r["demo"]), {}).setdefault(
                b, []).append(r["score"])
    return out


def paired_deltas(tuned: list[dict], base: list[dict], n_boot: int, rng) -> dict:
    """Tuned-minus-base AUROC deltas under a paired instance bootstrap.

    Both models are evaluated on the same resample of instances, so the delta
    distribution reflects weight change, not sampling: the trajectories are
    identical rows scored twice.
    """
    ti, bi = by_instance(tuned), by_instance(base)
    insts = sorted(set(ti) & set(bi))

    def stats(sel, table):
        S = [s for i in sel for s in table[i].get("S", [])]
        N = [s for i in sel for s in table[i].get("near", [])]
        G = [s for i in sel for s in table[i].get("gross", [])]
        if not S or not N or not G:
            return None
        return auroc(S, N), auroc(S, G)

    pt_t, pt_b = stats(insts, ti), stats(insts, bi)
    point = {"tuned_near": pt_t[0], "tuned_gross": pt_t[1],
             "base_near": pt_b[0], "base_gross": pt_b[1],
             "delta_near": pt_t[0] - pt_b[0], "delta_gross": pt_t[1] - pt_b[1]}

    dn, dg, dd = [], [], []
    for _ in range(n_boot):
        sel = [insts[i] for i in rng.choice(len(insts), len(insts))]
        st, sb = stats(sel, ti), stats(sel, bi)
        if st is None or sb is None:
            continue
        dn.append(st[0] - sb[0])
        dg.append(st[1] - sb[1])
        dd.append((st[0] - sb[0]) - (st[1] - sb[1]))
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
    return {**point, "n_instances": len(insts),
            "delta_near_ci": ci(dn), "delta_gross_ci": ci(dg),
            "dissociation": point["delta_near"] - point["delta_gross"],
            "dissociation_ci": ci(dd)}


def near_selection(rows: list[dict]) -> tuple[float, int]:
    """Best-of-3 accuracy over (1 success, 2 near distractors), exact over
    subsets, ties split — the estimator of Part 6, reduced to the near regime."""
    acc, n = 0.0, 0
    for inst, bands in by_instance(rows).items():
        S, N = bands.get("S", []), bands.get("near", [])
        if not S or len(N) < 2:
            continue
        s = float(np.mean(S))
        wins = 0.0
        combos = list(combinations(N, 2))
        for pair in combos:
            top = max([s, *pair])
            tied = [x for x in [s, *pair] if x == top]
            wins += (1.0 / len(tied)) if s == top else 0.0
        acc += wins / len(combos)
        n += 1
    return (acc / n if n else float("nan")), n


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--scores", type=Path, default=Path("results/repair"))
    p.add_argument("--out", type=Path, default=Path("results/repair_analysis.json"))
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    args = p.parse_args()

    result: dict = {}
    for cond in ("binary", "calibrated"):
        rng = np.random.default_rng(SEED)
        held_t, held_b, trans_t, trans_b = [], [], [], []
        for suite, tasks in HELD_OUT.items():
            for kind, acc in (("tuned", held_t), ("base", held_b)):
                f = args.scores / f"scores_{kind}_{cond}__{suite}.json"
                if not f.exists():
                    continue
                acc += [{**r, "suite": suite} for r in json.loads(f.read_text())
                        if r["task_id"] in tasks]
        for kind, acc in (("tuned", trans_t), ("base", trans_b)):
            f = args.scores / f"scores_{kind}_{cond}__{TRANSFER}.json"
            if f.exists():
                acc += [{**r, "suite": TRANSFER} for r in json.loads(f.read_text())]

        if not held_t or not held_b:
            print(f"[{cond}] score files missing — skipping")
            continue

        held = paired_deltas(held_t, held_b, args.n_boot, rng)
        trans = paired_deltas(trans_t, trans_b, args.n_boot, rng) if trans_t else None
        sel_t, n_sel = near_selection(held_t)
        sel_b, _ = near_selection(held_b)

        primary_met = held["delta_near_ci"][0] > 0
        dissociation_met = primary_met and held["dissociation_ci"][0] > 0
        result[cond] = {
            "held_out": held, "transfer": trans,
            "near_selection": {"tuned": sel_t, "base": sel_b, "random": 1 / 3,
                               "n_instances": n_sel},
            "primary_met": bool(primary_met),
            "dissociation_met": bool(dissociation_met),
        }
        print(f"\n=== {cond} (held-out tasks, n={held['n_instances']} inst) ===")
        print(f"  near : {held['base_near']:.3f} -> {held['tuned_near']:.3f}  "
              f"delta {held['delta_near']:+.3f} {held['delta_near_ci']}")
        print(f"  gross: {held['base_gross']:.3f} -> {held['tuned_gross']:.3f}  "
              f"delta {held['delta_gross']:+.3f} {held['delta_gross_ci']}")
        print(f"  dissociation (near-gross delta): {held['dissociation']:+.3f} "
              f"{held['dissociation_ci']}")
        print(f"  near-regime best-of-3: {sel_b:.3f} -> {sel_t:.3f} (random 0.333)")
        if trans:
            print(f"  transfer ({TRANSFER}): near {trans['base_near']:.3f} -> "
                  f"{trans['tuned_near']:.3f} {trans['delta_near_ci']}, "
                  f"gross {trans['base_gross']:.3f} -> {trans['tuned_gross']:.3f}")
        print(f"  PRIMARY {'MET' if primary_met else 'NOT MET'}; "
              f"dissociation {'MET' if dissociation_met else 'NOT MET'}")

    args.out.write_text(json.dumps(result, indent=1))
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
