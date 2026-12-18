#!/usr/bin/env python3
"""Is a replay's outcome a fixed function of the push? (rebuttal)

The dense sweep shows success flipping back and forth with push magnitude on some
instances, most of all on LIBERO-Goal. A flip can mean two things. The outcome may
depend sensitively on the push and be the same every time, which is a property of
the task. Or the same command may give different outcomes on different runs, which
is replay noise, and then a count of non-monotone instances mixes the two. The
generated pools hint at the second: the rung at exactly the bisected boundary
sometimes re-simulates as a success.

For every instance the sweep covered, this replays a few of the sweep's own
magnitudes:

  boundary   the bisected boundary
  first      the first failure on the sweep's grid
  flip       up to MAX_FLIPS grid points out of line with the eventual trend:
             failures before the first sustained run of failures, and successes
             after it
  safe       a success well below the first failure
  deep       a failure well above the boundary

Each is replayed REPEATS times in the env already in use with the commands held
fixed, in shuffled order so that no magnitude always follows the same one. The env
is then rebuilt and the base replay redone, so the perturbation is rebuilt from
scratch as a new generation run would, and each is replayed FRESH_REPEATS times.
The sweep's own outcome at each magnitude is kept for comparison. One JSON line per
instance, appended as it finishes, so a timeout loses nothing.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from nearmiss.envs.base import force_egl  # noqa: E402

force_egl()

from nearmiss.boundary import PERTURB_SPECS, ActionRollout  # noqa: E402
from nearmiss.envs.libero import LiberoHarness, ensure_libero_config  # noqa: E402

REPEATS = 3
FRESH_REPEATS = 2
MAX_FLIPS = 4
RUN = 5  # consecutive failing grid points that count as sustained, as rebuttal_checks.py


def first_sustained(mags, ok, run=RUN):
    fail = ~ok
    for i in range(len(mags) - run + 1):
        if fail[i:i + run].all():
            return float(mags[i])
    return None


def choose_points(rec, rng) -> list[dict]:
    """The magnitudes to repeat for one instance, each with the sweep's outcome where known."""
    mags, ok = np.array(rec["magnitudes"]), np.array(rec["success"]).astype(bool)
    b = rec["bisected_boundary"]
    outcome = lambda m: bool(ok[np.argmin(np.abs(mags - m))])  # noqa: E731
    pts = [{"kind": "boundary", "m": b, "sweep": None}]
    fails = mags[~ok]
    if len(fails):
        first = float(fails[0])
        pts.append({"kind": "first", "m": first, "sweep": False})
        safe = mags[ok & (mags <= 0.5 * first)]
        if len(safe):
            pts.append({"kind": "safe", "m": float(safe[-1]), "sweep": True})
    deep = mags[~ok & (mags >= 1.5 * b)]
    if len(deep):
        pts.append({"kind": "deep", "m": float(deep[0]), "sweep": False})
    p = first_sustained(mags, ok)
    if p is not None:
        out_of_line = np.concatenate([mags[~ok & (mags < p)], mags[ok & (mags > p)]])
        if len(out_of_line):
            picks = rng.choice(out_of_line, min(MAX_FLIPS, len(out_of_line)), replace=False)
            pts += [{"kind": "flip", "m": float(m), "sweep": outcome(m)} for m in picks]
    return pts


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="LIBERO")
    p.add_argument("--suite", required=True)
    p.add_argument("--datasets", required=True)
    p.add_argument("--task-ids", type=int, nargs="+", required=True)
    p.add_argument("--n-demos", type=int, default=5)
    p.add_argument("--sweep-dir", type=Path, default=Path("results/dense_sweep"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-minutes", type=float, default=54.0)
    args = p.parse_args()

    ensure_libero_config(args.repo)
    h = LiberoHarness(suite=args.suite)
    spec = PERTURB_SPECS["terminal_offset"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {(r["task_id"], r["demo"]) for r in map(json.loads, args.out.open())}
    t0 = time.time()
    for task_id in args.task_ids:
        swept = {}
        for line in (args.sweep_dir / f"{args.suite}_{task_id}.jsonl").open():
            r = json.loads(line)
            if "success" in r:
                swept[r["demo"]] = r
        demos = {d.demo_id: d for d in h.load_demos(task_id, args.datasets, n=args.n_demos)}
        for demo_id, rec in swept.items():
            if (task_id, demo_id) in done:
                continue
            if (time.time() - t0) / 60 > args.max_minutes:
                print("time budget reached; rerun to resume", flush=True)
                return 0
            d = demos[demo_id]
            rng = np.random.default_rng([task_id, int(demo_id.split("_")[1])])
            points = choose_points(rec, rng)

            def run(base, repeats):
                results = {i: [] for i in range(len(points))}
                perts = {i: spec["apply"](ActionRollout(d.actions, base.ee_path), float(pt["m"]))
                         for i, pt in enumerate(points)}
                for _ in range(repeats):
                    for i in rng.permutation(len(points)):
                        i = int(i)
                        results[i].append(int(h.replay(task_id, d.init_state, perts[i],
                                                       render=False).success))
                return results, perts

            base = h.replay(task_id, d.init_state, d.actions, render=False)
            same, perts = run(base, REPEATS)
            h.close()
            base2 = h.replay(task_id, d.init_state, d.actions, render=False)
            fresh, perts2 = run(base2, FRESH_REPEATS)
            for i, pt in enumerate(points):
                pt["same_env"], pt["fresh_env"] = same[i], fresh[i]
                # Did rebuilding the base replay change the commands themselves?
                pt["commands_changed"] = float(np.abs(np.asarray(perts[i]) - np.asarray(perts2[i])).max())
            out = {"suite": args.suite, "task_id": task_id, "demo": demo_id,
                   "bisected_boundary": rec["bisected_boundary"],
                   "base_success_same_env": bool(base.success),
                   "base_success_fresh_env": bool(base2.success),
                   "ee_path_change_m": float(np.abs(np.asarray(base.ee_path) - np.asarray(base2.ee_path)).max()),
                   "points": points}
            with args.out.open("a") as f:
                f.write(json.dumps(out) + "\n")
            flips = sum(len(set(pt["same_env"] + pt["fresh_env"])) > 1 for pt in points)
            print(f"  t{task_id} {demo_id}: {len(points)} points, {flips} disagree "
                  f"({time.time() - t0:.0f}s)", flush=True)
    print("REPLAY_NOISE complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
