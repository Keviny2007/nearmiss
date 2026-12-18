#!/usr/bin/env python3
"""Did each rollout end in success, or only pass through it? (rebuttal)

`LiberoHarness.replay` has called a rollout a success if the task's predicate held
at any step, so a push can carry an object through the goal and leave it far away
with the label still "success". The rendered frames and the judges' scores are of
the whole rollout, last frame included.

This replays every rollout of the given pools and records the any-step label, the
predicate on the final state, and the predicate after a short idle tail, with the
commands rebuilt the way generation built them. Replays aren't bit-identical, so
each row also keeps the object's final offset in the stored rollout and in this
replay: where they agree, the final-state label carries over to the rollout that
was rendered and scored. Each instance's boundary is also bisected again by the
final-state label, so failures can be re-placed against it without re-scoring. One
JSON line per instance, appended as it finishes, so a timeout loses nothing and a
rerun resumes.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from nearmiss.envs.base import force_egl  # noqa: E402

force_egl()

import numpy as np  # noqa: E402

from nearmiss.boundary import (  # noqa: E402
    PERTURB_SPECS, RAMP_START, ActionRollout, FinalStateLabels, find_boundary,
)
from nearmiss.envs.libero import LiberoHarness, ensure_libero_config  # noqa: E402
from nearmiss.envs.targets import obj_of_interest, target_offset  # noqa: E402
from nearmiss.perturb import terminal_position_offset  # noqa: E402

SETTLE_STEPS = 25  # about a second at LIBERO's 20 Hz control rate


def row_record(row: dict, r, offset) -> dict:
    steps = r.success_steps
    return {"traj_id": row["traj_id"], "condition": row["condition"],
            "multiple": row.get("boundary_multiple", 0.0), "magnitude": row["magnitude"],
            "stored_success": bool(row["success"]), "stored_offset_m": row.get("target_offset_m"),
            "any_step": bool(r.success), "final": bool(r.success_final), "settled": r.success_settled,
            "n_true": len(steps), "first_true": steps[0] if steps else None,
            "last_true": steps[-1] if steps else None, "n_steps": r.n_steps, "offset_m": offset}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="LIBERO")
    p.add_argument("--suite", required=True)
    p.add_argument("--datasets", required=True)
    p.add_argument("--pool", required=True, help="pool name under --data")
    p.add_argument("--data", type=Path, default=Path("data/scripted"))
    p.add_argument("--task-ids", type=int, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--settle", type=int, default=SETTLE_STEPS)
    p.add_argument("--max-minutes", type=float, default=54.0)
    p.add_argument("--perturbation", default="terminal_offset", choices=sorted(PERTURB_SPECS),
                   help="as the pool was generated")
    p.add_argument("--direction", type=float, nargs=3, default=None, help="as the pool was generated")
    p.add_argument("--ramp-start", type=float, default=None, help="as the pool was generated")
    args = p.parse_args()

    ensure_libero_config(args.repo)
    h = LiberoHarness(suite=args.suite)
    spec = PERTURB_SPECS[args.perturbation]
    if args.direction is not None or args.ramp_start is not None:
        if args.perturbation != "terminal_offset":
            raise SystemExit("--direction/--ramp-start apply only to terminal_offset")
        direction = np.array(args.direction if args.direction is not None else [1.0, 0.0, 0.0])
        ramp = RAMP_START if args.ramp_start is None else args.ramp_start
        spec = {**spec, "apply": lambda rollout, magnitude: terminal_position_offset(
            rollout, magnitude, direction=direction, ramp_start_frac=ramp)}
    rows = json.loads((args.data / args.pool / "index.json").read_text())
    by_instance = defaultdict(list)
    for r in rows:
        if r["task_id"] in args.task_ids:
            by_instance[(r["task_id"], r["demo"])].append(r)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {(r["task_id"], r["demo"]) for r in map(json.loads, args.out.open())}
    t0 = time.time()
    with args.out.open("a") as out:
        for task_id in args.task_ids:
            pair = obj_of_interest(h.bddl_path(task_id))
            instances = sorted(k for k in by_instance if k[0] == task_id and k not in done)
            if not instances:
                continue
            demos = {d.demo_id: d for d in h.load_demos(task_id, args.datasets, n=1000)}
            for key in instances:
                if (time.time() - t0) / 60 > args.max_minutes:
                    print("time budget reached; rerun to resume", flush=True)
                    h.close()
                    return 0
                d = demos[key[1]]
                base = h.replay(task_id, d.init_state, d.actions, render=False, settle_steps=args.settle)
                records = []
                for row in by_instance[key]:
                    if row["condition"] == "S":
                        r = base
                    else:
                        pert = spec["apply"](ActionRollout(d.actions, base.ee_path), float(row["magnitude"]))
                        r = h.replay(task_id, d.init_state, pert, render=False, settle_steps=args.settle)
                    records.append(row_record(row, r, target_offset(r.object_pos, pair)))
                stored = next((r["boundary"] for r in by_instance[key] if r.get("boundary") is not None), None)
                # Search only from a base that ends in success, as generation requires of its base.
                final_b = (find_boundary(FinalStateLabels(h), task_id, d, base, spec)
                           if stored is not None and base.success_final else None)
                out.write(json.dumps({"pool": args.pool, "task_id": task_id, "demo": key[1], "rows": records,
                                      "stored_boundary": stored, "boundary_final": final_b,
                                      "base_final": bool(base.success_final)}) + "\n")
                out.flush()
                print(f"t{task_id} {key[1]}: {len(records)} rollouts, {time.time() - t0:.0f}s", flush=True)
    h.close()
    print("FINAL_LABELS_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
