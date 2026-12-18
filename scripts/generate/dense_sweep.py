#!/usr/bin/env python3
"""Check the six-step bisection against a dense sweep of push magnitudes (rebuttal).

The bisection assumes that success is monotone in the push: it brackets the
boundary between `lo` (assumed to succeed) and `hi` (checked to fail) and halves
the bracket six times. A reviewer asked how often success is non-monotone,
whether the bisection finds the *first* failure transition, and whether the
near/gross band assignments survive a denser search.

For each instance this replays the predicate only (no rendering) on a grid that
is fine (`--fine` step) up to 1.5x the bisected boundary, where the first
transition and the near band live, and coarser (`--coarse` step) from there to
the larger of 4.5x the boundary and the bracket's `hi`, which covers the gross
band. One JSON line per instance, appended as it finishes so a timeout loses
nothing.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from nearmiss.envs.base import force_egl  # noqa: E402

force_egl()

from nearmiss.boundary import (  # noqa: E402
    BOUNDARY_MULTIPLIERS, PERTURB_SPECS, SEARCH_ITERS, ActionRollout, FinalStateLabels, SettledLabels, find_boundary,
)
from nearmiss.config import GROSS_MIN_MULT, NEAR_MAX_MULT  # noqa: E402
from nearmiss.envs.libero import LiberoHarness, ensure_libero_config  # noqa: E402


def grid(boundary: float, hi: float, fine: float, coarse: float) -> np.ndarray:
    a = np.arange(fine, 1.5 * boundary + fine / 2, fine)
    b = np.arange(a[-1] + coarse, max(4.5 * boundary, hi) + coarse / 2, coarse)
    return np.round(np.concatenate([a, b]), 6)


def scene_seed(task_id: int, demo_id: str) -> int:
    """A seed of the instance's own, so that held scenes aren't shared across tasks."""
    return 1000 * (task_id + 1) + int(demo_id.split("_")[-1])


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="LIBERO")
    p.add_argument("--suite", required=True)
    p.add_argument("--datasets", required=True)
    p.add_argument("--task-ids", type=int, nargs="+", required=True)
    p.add_argument("--n-demos", type=int, default=5)
    p.add_argument("--demo-offset", type=int, default=0)
    p.add_argument("--fine", type=float, default=0.005)
    p.add_argument("--coarse", type=float, default=0.02)
    p.add_argument("--freeze-scene", action="store_true",
                   help="hold each instance's scene fixed across its replays, so that the "
                        "outcome is a function of the push alone (replay_seed_check.py)")
    p.add_argument("--label", choices=["any_step", "final"], default="any_step",
                   help="which reading of the predicate decides `success` and centres the grid. "
                        "Every reading is recorded either way.")
    p.add_argument("--settle", type=int, default=25,
                   help="idle steps before the settled reading of the predicate (about a second at 20 Hz)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    ensure_libero_config(args.repo)
    raw = LiberoHarness(suite=args.suite)
    raw.freeze_scene = args.freeze_scene
    h = FinalStateLabels(raw) if args.label == "final" else raw
    spec = PERTURB_SPECS["terminal_offset"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {(r["task_id"], r["demo"]) for r in map(json.loads, args.out.open())}
    t0 = time.time()
    for task_id in args.task_ids:
        demos = h.load_demos(task_id, args.datasets, n=args.n_demos, offset=args.demo_offset)
        for d in demos:
            if (task_id, d.demo_id) in done:
                continue
            seed = scene_seed(task_id, d.demo_id)
            h.new_scene(seed)
            base = h.replay(task_id, d.init_state, d.actions, render=False, settle_steps=args.settle)
            rec = {"suite": args.suite, "task_id": task_id, "demo": d.demo_id,
                   "freeze_scene": args.freeze_scene, "scene_seed": seed if args.freeze_scene else None,
                   "label": args.label, "settle_steps": args.settle,
                   "baseline_success": bool(base.success), "baseline_final": bool(base.success_final),
                   "baseline_settled": bool(base.success_settled)}
            # What the same six-step search finds under each reading of the predicate.
            rec["bisected_boundary_final"] = (find_boundary(FinalStateLabels(raw), task_id, d, base, spec, iters=SEARCH_ITERS)
                                              if base.success_final else None)
            rec["bisected_boundary_settled"] = (find_boundary(SettledLabels(raw, args.settle), task_id, d, base, spec,
                                                              iters=SEARCH_ITERS)
                                                if base.success_settled else None)
            if base.success:
                b = find_boundary(h, task_id, d, base, spec, iters=SEARCH_ITERS)
                rec["bisected_boundary"] = b
                if b is not None:
                    mags = grid(b, spec["hi"], args.fine, args.coarse)
                    ok, any_step, final, settled = [], [], [], []
                    for m in mags:
                        pert = spec["apply"](ActionRollout(d.actions, base.ee_path), float(m))
                        r = h.replay(task_id, d.init_state, pert, render=False, settle_steps=args.settle)
                        ok.append(bool(r.success))
                        final.append(int(r.success_final))
                        settled.append(int(r.success_settled))
                        any_step.append(int(r.success_final or bool(r.success_steps)))
                    ok = np.array(ok)
                    rec |= {"success_any_step": any_step, "success_final": final, "success_settled": settled}
                    fails = mags[~ok]
                    first = float(fails[0]) if len(fails) else None
                    if args.freeze_scene:
                        # A held scene must give the same outcome twice, or the sweep
                        # says nothing that the unheld one did not.
                        idx = sorted({int(i) for i in np.linspace(0, len(mags) - 1, 6)}
                                     | {int(np.argmax(~ok)), int(np.searchsorted(mags, b))
                                        if np.searchsorted(mags, b) < len(mags) else len(mags) - 1})
                        rec["repeat_check"] = []
                        for i in idx:
                            r = h.replay(task_id, d.init_state,
                                         spec["apply"](ActionRollout(d.actions, base.ee_path), float(mags[i])),
                                         render=False, settle_steps=args.settle)
                            rec["repeat_check"].append({
                                "m": float(mags[i]), "sweep": int(ok[i]), "again": int(r.success),
                                "sweep_final": final[i], "again_final": int(r.success_final),
                                "sweep_settled": settled[i], "again_settled": int(r.success_settled)})
                    rec |= {
                        "magnitudes": mags.tolist(), "success": ok.astype(int).tolist(),
                        "first_failure": first,
                        # Any success after the first failure is a non-monotone
                        # stretch the bisection could have stepped over. The
                        # bisected boundary is itself a verified failure, so a
                        # grid with no failure at all is non-monotone too.
                        "successes_after_first_failure": int(ok[mags > first].sum()) if first else 0,
                        "n_flips": int(np.abs(np.diff(ok.astype(int))).sum()),
                        "monotone": bool(first is not None and not ok[mags > first].any()),
                    }
                    if first:
                        # The submission's rollouts sit at multiples of the
                        # bisected boundary; re-express them against the first
                        # failure and see whether any changes band. b is a
                        # verified failure that need not be a grid point, so the
                        # first failure is min(grid, b): otherwise grid rounding
                        # alone would move rollouts across band edges.
                        first_true = min(first, b)
                        rec["first_failure_incl_bisected"] = first_true
                        bands = {}
                        for mult in BOUNDARY_MULTIPLIERS:
                            m2 = mult * (b / first_true)  # b / b is exactly 1; b * mult / b need not be
                            bands[f"{mult:g}"] = {
                                "dense_multiple": m2,
                                "band": "near" if 1.0 <= mult <= NEAR_MAX_MULT else
                                        "gross" if mult >= GROSS_MIN_MULT else "other",
                                "dense_band": "near" if 1.0 <= m2 <= NEAR_MAX_MULT else
                                              "gross" if m2 >= GROSS_MIN_MULT else
                                              "below" if m2 < 1.0 else "between"}
                        rec["bands"] = bands
            with args.out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  t{task_id} {d.demo_id}: boundary {rec.get('bisected_boundary')} "
                  f"first {rec.get('first_failure')} flips {rec.get('n_flips')} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    raw.close()
    print("SWEEP_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
