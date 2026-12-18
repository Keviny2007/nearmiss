#!/usr/bin/env python3
"""Does a judge's score jump where the task stops being completed? (rebuttal, reviewer gzbz 3)

A judge that only follows distance from the goal scores a failure just past the
boundary about as it scores a success just short of it. A judge that also checks
completion takes something extra away when the task fails. The submission tried to
measure that extra by comparing successes and failures that ended equally far from
the goal. By a label that reads how a rollout ended, that comparison hardly exists on
LIBERO-Spatial, because success there is close to a function of distance: a rollout
that ends past 3 cm has failed. So this compares the two sides of the boundary, as a
discontinuity:

    score = instance effect + jump * failed + slope(distance) + error

Rollouts are compared only within their own instance, so the task, scene and demo are
held fixed; the unperturbed success takes no part. There are two ways to pick the
rollouts near the boundary:

    by_distance  ending within a bandwidth of the predicate's 3 cm (LIBERO-Spatial), with a
                 separate distance slope on each side. This is the test of completion
                 against distance.
    by_multiple  pushed between 0.5 and 1.7 times the instance's boundary, on any suite, with
                 a slope in the size of the push on each side. This is only a jump at the boundary: on
                 LIBERO-Object an object that misses the basket ends about 6 cm further off
                 than one that lands in it, with almost nothing between, so distance and
                 completion change together and these rollouts can't tell them apart.
    by_multiple_distance_slope  as by_multiple, with the slope in distance instead. A straight
                 line can't follow a distance that leaps, so on LIBERO-Object it overcorrects
                 and the jump comes out negative. Kept to show that, not to quote there.

Rollouts come from results/relabeled/<variant>, so `failed` is the corrected label. The
jump is reported as the penalty for failing (positive means failures score lower), in
the judge's own score units and as a share of its drop from success to gross failure.
Its interval says what size of completion-sensitive effect the data still allow. The
slope is assumed smooth across the boundary; a real state change there, such as an
object tipping off a plate, counts towards the jump, as it should for anything a judge
can see. Intervals resample instances.

Output: results/completion_jump.json
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analyze"))
import h3_experiment as h3  # noqa: E402
from nearmiss.config import FUNCTIONAL_MIN, GROSS_MIN_MULT  # noqa: E402

JUDGES = ["roboreward8b", "roboreward8b_ours", "topreward_q3vl8", "q3vl8_binary", "7b_binary",
          "pixtral_rubric", "smolvlm2_graded", "dinov2_crop50", "siglip_goal",
          "gpt55_binary", "gpt55_zs", "claude_binary", "claude_zs"]
THRESHOLD_M = 0.03
BANDWIDTHS_M = (0.01, 0.015, 0.02)
MULTIPLE_WINDOW = (0.5, 1.7)
MIN_INSTANCES = 10


def by_instance(rows: list[dict]) -> dict[tuple, list[dict]]:
    out = collections.defaultdict(list)
    for r in rows:
        out[(r["task_id"], r["demo"])].append(r)
    return out


def within(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One instance's normal equations after removing its mean."""
    x = X - X.mean(axis=0)
    return x.T @ x, x.T @ (y - y.mean())


def fit(xtx: np.ndarray, xty: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Coefficients from instances' normal equations, each counted `weights` times."""
    a = (xtx if weights is None else xtx * weights[:, None, None]).sum(axis=0)
    b = (xty if weights is None else xty * weights[:, None]).sum(axis=0)
    return np.linalg.lstsq(a, b, rcond=None)[0]


def jump(rows: list[dict], columns, keep, n_boot: int = 1000, seed: int = 0) -> dict | None:
    """The jump at the boundary, from `columns(row) = [failed, *covariates]` on rows that `keep` selects."""
    groups = []
    n_rows = n_ok = n_fail = 0
    for rs in by_instance(rows).values():
        sel = [r for r in rs if r["condition"] in ("P_ok", "F") and keep(r)]
        if not any(r["condition"] == "F" for r in sel) or not any(r["condition"] == "P_ok" for r in sel):
            continue  # an instance with one side only says nothing about a jump
        groups.append(within(np.array([r["score"] for r in sel], float),
                             np.array([columns(r) for r in sel], float)))
        n_rows += len(sel)
        n_fail += sum(r["condition"] == "F" for r in sel)
        n_ok += sum(r["condition"] == "P_ok" for r in sel)
    if len(groups) < MIN_INSTANCES:
        return {"n_inst": len(groups), "thin": True}
    xtx, xty = np.stack([g[0] for g in groups]), np.stack([g[1] for g in groups])
    rng = np.random.default_rng(seed)
    n = len(groups)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=n_boot)
    boots = np.array([fit(xtx, xty, w)[0] for w in weights])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # The penalty for failing: a judge that takes something away has a negative coefficient.
    return {"penalty": float(-fit(xtx, xty)[0]), "ci": [float(-hi), float(-lo)], "n_inst": n, "n_rows": n_rows,
            "n_ok": n_ok, "n_failed": n_fail}


def distance_columns(threshold: float = THRESHOLD_M):
    def columns(r):
        d = r["target_offset_m"] - threshold
        return [float(r["condition"] == "F"), d * (d < 0), d * (d >= 0)]
    return columns


def offset_or_multiple_columns(r):
    """A slope in distance, or in the multiple on tasks with no distance; never one slope for both."""
    d = r.get("target_offset_m")
    return [float(r["condition"] == "F"), 0.0 if d is None else d, r["boundary_multiple"] if d is None else 0.0]


def multiple_columns(r):
    """A slope in the size of the push on each side of the boundary, for tasks where the distance leaps."""
    x = r["boundary_multiple"] - 1.0
    return [float(r["condition"] == "F"), x * (x < 0), x * (x >= 0)]


def drop_to_gross(rows: list[dict]) -> float:
    S = {(r["task_id"], r["demo"]): r["score"] for r in rows if r["condition"] == "S"}
    d = [S[(r["task_id"], r["demo"])] - r["score"] for r in rows
         if r["condition"] == "F" and r.get("boundary_multiple", 0) >= GROSS_MIN_MULT and (r["task_id"], r["demo"]) in S]
    return float(np.mean(d)) if d else float("nan")


def with_share(est: dict | None, drop: float) -> dict | None:
    if est is None or "penalty" not in est:
        return est
    share = drop > 0
    return {**est, "drop_to_gross": drop, "share": est["penalty"] / drop if share else None,
            "ci_share": [c / drop for c in est["ci"]] if share else None}


def judge_cell(rows: list[dict], suite: str, n_boot: int) -> dict:
    m = h3.rung_metrics(rows)
    drop = drop_to_gross(rows)
    has_all_offsets = all(r.get("target_offset_m") is not None for r in rows)
    cell = {"functional": bool(m["gross_auroc"] >= FUNCTIONAL_MIN), "gross_auroc": m["gross_auroc"],
            "near_auroc": m["near_auroc"]}
    lo, hi = MULTIPLE_WINDOW
    in_window = lambda r: lo <= r["boundary_multiple"] <= hi  # noqa: E731
    cell["by_multiple"] = with_share(jump(rows, multiple_columns, in_window, n_boot), drop)
    cell["by_multiple_distance_slope"] = with_share(jump(rows, offset_or_multiple_columns, in_window, n_boot), drop)
    if suite == "libero_spatial" and has_all_offsets:
        cell["by_distance"] = {}
        for bw in BANDWIDTHS_M:
            cell["by_distance"][f"{bw * 100:g}cm"] = with_share(
                jump(rows, distance_columns(), lambda r: abs(r["target_offset_m"] - THRESHOLD_M) <= bw, n_boot), drop)
    return cell


def fmt(c: dict | None) -> str:
    if c is None or "penalty" not in c:
        return f"thin (n={c['n_inst'] if c else 0})"
    share = f" {c['share']:+.0%}" if c.get("share") is not None else ""
    return f"{c['penalty']:+.3f} [{c['ci'][0]:+.3f},{c['ci'][1]:+.3f}]{share} n={c['n_inst']}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", nargs="+", default=["final", "settled", "agreed"])
    p.add_argument("--dir", type=Path, default=ROOT / "results/relabeled")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--out", type=Path, default=ROOT / "results/completion_jump.json")
    args = p.parse_args()
    out = {}
    for variant in args.variants:
        out[variant] = {}
        for suite in ("libero_spatial", "libero_object", "libero_goal"):
            out[variant][suite] = {}
            print(f"\n{variant} / {suite}: penalty for failing at the boundary [95% CI], share of the success-to-gross drop")
            for j in JUDGES:
                path = args.dir / variant / suite.removeprefix("libero_") / f"scores_{j}.json"
                if not path.exists():
                    continue
                rows = json.loads(path.read_text())
                c = out[variant][suite][j] = judge_cell(rows, suite, args.n_boot)
                line = f"  {j:20}{'' if c['functional'] else '(fails screen) '}by push size {fmt(c['by_multiple'])}"
                if "by_distance" in c:
                    line += " | by distance 1.5cm " + fmt(c["by_distance"]["1.5cm"])
                print(line, flush=True)
    args.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
