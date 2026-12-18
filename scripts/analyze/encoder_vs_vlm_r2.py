#!/usr/bin/env python3
"""Amendment 3's round-2 analysis, run once on the round-2 pools.

NOTHING HERE IS A NEW ESTIMATOR. `paired_judge_diff`, `near_win_probs`, `holm`
and the functionality screen are imported from `scripts/analyze/encoder_vs_vlm.py` and
`scripts/analyze/task_variance.py` and called unmodified, exactly as Amendment 3 §2
requires. This file is scaffolding: it points those functions at the round-2
directories, enforces the pre-registered contrast, and reports the realised n.

THE ONE THING THIS DOES DIFFERENTLY FROM `encoder_vs_vlm.py`, AND WHY.
That script picks the comparison VLM by taking the best one *on the data being
analysed*. That is the right call for an exploratory sweep and the wrong call
here: Amendment 3 §2 names both arms in advance --- `siglip_goal` minus
`roboreward8b` --- precisely because both were chosen by looking at round 1, and
re-selecting either on round-2 data would relaunder that choice. So the primary
below is the NAMED pair, not the best pair. The best-VLM contrast is still
computed and printed, clearly marked, as a descriptive secondary.

Reported quantities, in the order Amendment 3 fixes them:

  PRIMARY      siglip_goal - roboreward8b on libero_10 (geometric), near-band
               best-of-3, paired on instances, 95% bootstrap CI.
  SECONDARY    siglip_goal against every other functional VLM, Holm-corrected.
  SECONDARY    the same analysis on libero_10_trunc (structural failures).
  YIELD        realised analysable n against the pre-registered 90, reported
               whatever it is and never topped up (Amendment 3a/3b).

Run once, after generation and scoring complete. No interim looks.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# Amendment 3 §2, fixed in advance and not selected on these data.
PRIMARY_ENCODER = "siglip_goal"
PRIMARY_VLM = "roboreward8b"
PREREGISTERED_N = 90

POOLS = [
    ("libero_10 (geometric)", "results/ladder_10_r2", "primary"),
    ("libero_10_trunc (structural)", "results/ladder_10_trunc_r2", "secondary"),
]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "encoder_vs_vlm_r2.json")
    args = ap.parse_args()

    ev = _load_module("ev", ROOT / "scripts" / "analyze" / "encoder_vs_vlm.py")
    sr = _load_module("sr", ROOT / "scripts" / "analyze" / "selection_regime.py")
    tv = _load_module("tv", ROOT / "scripts" / "analyze" / "task_variance.py")

    # Functionality screen, computed on the single-stage suites exactly as
    # encoder_vs_vlm.py does it — never on the suite under analysis.
    single = [(s, d) for s, d in tv.DEFAULT_SUITES
              if s in ("libero_spatial", "libero_object", "libero_goal")
              and (ROOT / d).exists()]
    functional = [j for j in tv.DEFAULT_JUDGES
                  if tv.overall_auroc(single, j) >= tv.FUNCTIONAL_MIN]
    print(f"functional VLM judges ({len(functional)}): {functional}\n")

    if PRIMARY_VLM not in functional:
        print(f"NOTE: {PRIMARY_VLM} does not pass the functionality screen on the "
              f"single-stage suites. Amendment 3 named it in advance, so the "
              f"primary is still reported against it, with this stated.\n")

    out = {"preregistered_n": PREREGISTERED_N,
           "primary_contrast": f"{PRIMARY_ENCODER} - {PRIMARY_VLM}",
           "functional_judges": functional, "pools": {}}

    for label, d, role in POOLS:
        root = ROOT / d
        if not root.exists():
            print(f"== {label}: MISSING {d}"); continue

        def load(j):
            p = root / f"scores_{j}.json"
            return json.loads(p.read_text()) if p.exists() else None

        enc_rows = load(PRIMARY_ENCODER)
        if enc_rows is None:
            print(f"== {label}: no {PRIMARY_ENCODER} scores"); continue

        vlms = {j: r for j in functional if (r := load(j))}

        print(f"== {label}  [{role}]")

        # --- realised yield -------------------------------------------------
        n_analysable = len(ev.near_win_probs(enc_rows, sr))
        short = PREREGISTERED_N - n_analysable
        print(f"   analysable instances: {n_analysable} against a preregistered "
              f"{PREREGISTERED_N}" + (f"  ({short} SHORT)" if short > 0 else ""))

        # --- PRIMARY, named in advance --------------------------------------
        prim = None
        if PRIMARY_VLM in vlms:
            prim = ev.paired_judge_diff(enc_rows, vlms[PRIMARY_VLM], sr)
            if "diff" in prim:
                print(f"   PRIMARY  {PRIMARY_ENCODER} - {PRIMARY_VLM}: "
                      f"{prim['diff']:+.3f}  [{prim['ci'][0]:+.3f}, {prim['ci'][1]:+.3f}]  "
                      f"p={prim['p']:.3f}  n={prim['n_inst']}")
                verdict = ("excludes zero, POSITIVE" if prim["ci"][0] > 0 else
                           "excludes zero, NEGATIVE" if prim["ci"][1] < 0 else
                           "covers zero -> statistically indistinguishable")
                print(f"            decision rule: CI {verdict}")
            else:
                print(f"   PRIMARY  not estimable: n={prim.get('n_inst')} < 10")
        else:
            print(f"   PRIMARY  {PRIMARY_VLM} absent from this pool")

        # --- SECONDARY, Holm across the other functional VLMs ---------------
        rows, pvals = [], []
        for j, jr in vlms.items():
            res = ev.paired_judge_diff(enc_rows, jr, sr)
            if "diff" not in res:
                continue
            res.update({"encoder": PRIMARY_ENCODER, "vlm": j,
                        "is_primary": j == PRIMARY_VLM})
            rows.append(res); pvals.append(res["p"])
        for r, a in zip(rows, ev.holm(np.array(pvals))):
            r["p_holm"] = float(a)

        print("   secondary (Holm across all functional VLMs):")
        for r in sorted(rows, key=lambda x: -x["diff"]):
            tag = " <- PRIMARY" if r["is_primary"] else ""
            sig = "*" if r["p_holm"] < 0.05 else " "
            print(f"     {PRIMARY_ENCODER:<12} - {r['vlm']:<18} {r['diff']:+.3f}  "
                  f"[{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}]  p_holm={r['p_holm']:.3f}{sig}"
                  f"  n={r['n_inst']}{tag}")

        # Descriptive only: which VLM happens to be strongest here. Explicitly
        # NOT the primary, for the reason in this file's docstring.
        acc = {j: float(np.mean(list(ev.near_win_probs(r, sr).values())))
               for j, r in vlms.items()}
        if acc:
            best = max(acc, key=acc.get)
            print(f"   [descriptive, not the primary] strongest VLM here: "
                  f"{best} at {acc[best]:.3f}")

        out["pools"][label] = {
            "role": role, "dir": d, "n_analysable": n_analysable,
            "shortfall_vs_preregistered": max(0, short),
            "primary": prim, "secondary": rows,
            "descriptive_best_vlm": best if acc else None,
            "descriptive_vlm_accuracy": acc,
        }
        print()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
