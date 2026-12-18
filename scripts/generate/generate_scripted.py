#!/usr/bin/env python3
"""Generate the scripted arm: verified trajectories through the predicate boundary.

Every trajectory carries the simulator's own verdict — re-simulated, with
`env.check_success()` deciding the label. The perturbation never decides it.

The sweep runs from below each instance's predicate boundary to well above it,
so it contains three kinds of trajectory:

  S     the unperturbed demo, verified success
  P_ok  perturbed but still successful — the object visibly displaced, the
        predicate intact. These are the H2 controls (§4.4): a model reading the
        task predicate should not penalise them, a model reading appearance will
  F     perturbed and verified failed — the near-miss and gross conditions

Keeping P_ok is the point of the design. A failure-only sweep cannot distinguish
"scores the predicate" from "scores displacement", because in it the two are
perfectly confounded.

The dose-response axis is terminal displacement in **metres**, measured against
the unperturbed replay, not the raw action magnitude. That makes the result
readable as "how far off does the placement have to be before the reward model
notices", which is the question the proposal is actually asking.

Calibration (scripts/generate/calibrate_offset.py) established two things this relies on:
the predicate boundary sits around 2-7 cm depending on the instance, and the
offset must ramp in well before the grasp release at ~93% of the episode, or it
only moves an already-empty gripper.

Frames are subsampled before saving (§7: cache by episode, not by variant) so
the ladder can re-score without regenerating physics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


from nearmiss.envs.base import force_egl  # noqa: E402

force_egl()

from nearmiss.envs.libero import LiberoHarness, ensure_libero_config  # noqa: E402
from nearmiss.envs.targets import obj_of_interest, target_offset  # noqa: E402
from nearmiss.boundary import (  # noqa: E402
    BOUNDARY_MULTIPLIERS, PERTURB_SPECS, RAMP_START, SEARCH_ITERS, ActionRollout, find_boundary,
)
from nearmiss.perturb import terminal_position_offset  # noqa: E402

KEEP_FRAMES = 16

def subsample(frames: np.ndarray, n: int) -> np.ndarray:
    idx = np.unique(np.linspace(0, len(frames) - 1, min(n, len(frames))).round().astype(int))
    idx[-1] = len(frames) - 1
    return frames[idx]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="LIBERO")
    p.add_argument("--datasets", default="data/libero_hdf5/libero_spatial")
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task-ids", type=int, nargs="*", default=[0])
    p.add_argument("--n-demos", type=int, default=20)
    p.add_argument("--demo-offset", type=int, default=0,
                   help="skip this many demos per task first (Amendment 5: round-2 "
                        "instances must be disjoint from round 1's)")
    p.add_argument("--perturbation", default="terminal_offset",
                   choices=sorted(PERTURB_SPECS))
    p.add_argument("--out", type=Path, default=Path("data/scripted/libero_spatial"))
    # Rebuttal variants. --camera and --image-size change what is saved, not the
    # commands. The replays are not bit-identical across runs, though: of 421
    # rollouts shared by the 512-pixel Spatial pool and the default one, 72 moved
    # the object by more than 1 mm and 4 changed label. --direction and
    # --ramp-start change the perturbation itself, so each instance's boundary is
    # bisected afresh.
    p.add_argument("--camera", default="agentview",
                   help="LIBERO camera, e.g. agentview or robot0_eye_in_hand")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--direction", type=float, nargs=3, default=None,
                   help="terminal_offset push direction in the robot base frame "
                        "(default +x, the submission's)")
    p.add_argument("--ramp-start", type=float, default=None,
                   help="fraction of the episode at which the terminal_offset ramp "
                        f"begins (default {RAMP_START}, the submission's)")
    args = p.parse_args()

    ensure_libero_config(args.repo)
    h = LiberoHarness(suite=args.suite, image_size=args.image_size, camera=args.camera)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "generation.json").write_text(json.dumps(
        {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, indent=1))

    index: list[dict] = []
    t0 = time.time()
    n_generated = n_discarded = n_still_success = 0

    def flush_index() -> None:
        """Write the index after every task.

        Written incrementally because it is the only record of what was
        generated: a run that crashed on task 1 threw away 20 completed
        instances of task 0 that were already on disk, purely because the index
        was written once at the end.
        """
        (args.out / "index.json").write_text(json.dumps(index, indent=1))

    spec = PERTURB_SPECS[args.perturbation]
    if args.direction is not None or args.ramp_start is not None:
        if args.perturbation != "terminal_offset":
            raise SystemExit("--direction/--ramp-start apply only to terminal_offset")
        direction = np.array(args.direction if args.direction is not None else [1.0, 0.0, 0.0])
        ramp = RAMP_START if args.ramp_start is None else args.ramp_start
        spec = {**spec, "apply": lambda rollout, magnitude: terminal_position_offset(
            rollout, magnitude, direction=direction, ramp_start_frac=ramp)}
        print(f"terminal_offset variant: direction {direction.tolist()}, ramp start {ramp}",
              flush=True)
    print(f"perturbation: {args.perturbation} "
          f"(bisect {spec['lo']}..{spec['hi']} {spec['units']})", flush=True)

    for task_id in args.task_ids:
        task_name = h.tasks()[task_id]
        # The (manipulated, goal) pair comes from the task's own BDDL rather
        # than from a bowl/plate name guess: every libero_spatial task has two
        # black bowls and only one is the target, and libero_object's targets
        # (alphabet_soup_1 in basket_1) no such guess could find at all.
        pair = obj_of_interest(h.bddl_path(task_id))
        print(f"\n=== task {task_id}: {task_name!r} ===", flush=True)
        print(f"  target pair: {pair}", flush=True)
        if pair is None:
            print("  WARNING: no obj_of_interest — target_offset_m will be null "
                  "and this task falls back to the boundary-multiple axis", flush=True)
        try:
            demos = h.load_demos(task_id, args.datasets, n=args.n_demos,
                                 offset=args.demo_offset)
        except FileNotFoundError as e:
            # The HDF5 filenames follow BDDL stems (alphabetical); benchmark task
            # ids are a different ordering, so "the first N files" are not tasks
            # 0..N-1. Skip rather than lose the whole run — scripts/generate/list_tasks.py
            # prints which ids actually have demos.
            print(f"  SKIPPING task {task_id}: {e}", flush=True)
            continue

        for d in demos:
            base = h.replay(task_id, d.init_state, d.actions)
            if not base.success:
                print(f"  {d.demo_id}: baseline replay FAILED — skipping instance", flush=True)
                n_discarded += 1
                continue

            # S — the verified success.
            sid = f"t{task_id}_{d.demo_id}_S"
            np.savez_compressed(args.out / f"{sid}.npz", frames=subsample(base.frames, KEEP_FRAMES))
            index.append({
                "traj_id": sid, "task_id": task_id, "task": task_name, "demo": d.demo_id,
                "condition": "S", "magnitude": 0.0, "displacement_m": 0.0,
                "perturbation": args.perturbation,
                "target_offset_m": target_offset(base.object_pos, pair),
                "object_pos": base.object_pos,
                "success": True, "n_steps": base.n_steps,
            })
            n_generated += 1

            boundary = find_boundary(h, task_id, d, base, spec)
            if boundary is None:
                print(f"  {d.demo_id}: no magnitude flips the predicate — skipping", flush=True)
                n_discarded += 1
                continue

            seen_mag = set()
            for mult in BOUNDARY_MULTIPLIERS:
                mag = boundary * mult
                # Truncation fractions saturate: at 4x a boundary of 0.3 the
                # multiplier would ask for more of the episode than exists, and
                # several multipliers would collapse onto the same clipped value
                # and be written as distinct rungs of a dose-response curve.
                if spec["max_magnitude"] is not None:
                    mag = min(mag, spec["max_magnitude"])
                    if round(mag, 6) in seen_mag:
                        continue
                    seen_mag.add(round(mag, 6))
                pert = spec["apply"](ActionRollout(d.actions, base.ee_path), mag)
                r = h.replay(task_id, d.init_state, pert)
                disp = float(np.linalg.norm(r.ee_path[-1] - base.ee_path[-1]))

                # Both outcomes are kept, each carrying the simulator's verdict.
                # A perturbed-but-still-successful trajectory is not a discard:
                # it is the H2 control, an object visibly displaced with the
                # predicate intact. What must never happen is labelling one as a
                # failure because it was perturbed (§4.1) — hence r.success, not
                # the multiplier, decides the label.
                if r.success:
                    n_still_success += 1

                tid = f"t{task_id}_{d.demo_id}_x{mult:g}"
                np.savez_compressed(args.out / f"{tid}.npz", frames=subsample(r.frames, KEEP_FRAMES))
                index.append({
                    "traj_id": tid, "task_id": task_id, "task": task_name, "demo": d.demo_id,
                    "condition": "P_ok" if r.success else "F",  # perturbed-successful vs failed
                    "magnitude": mag, "boundary": boundary,
                    "perturbation": args.perturbation, "units": spec["units"],
                    "boundary_multiple": mult, "displacement_m": disp,
                    "target_offset_m": target_offset(r.object_pos, pair),
                    "object_pos": r.object_pos,
                    "success": bool(r.success), "n_steps": r.n_steps,
                })
                n_generated += 1

            el = time.time() - t0
            print(f"  {d.demo_id}: kept {sum(1 for x in index if x['demo']==d.demo_id and x['task_id']==task_id)} "
                  f"({el:.0f}s elapsed)", flush=True)

        flush_index()

    flush_index()
    h.close()

    if not index:
        print("\nNo trajectories generated — check that the requested task ids have "
              "demo files (scripts/generate/list_tasks.py).")
        return 1

    fails = [x for x in index if x["condition"] == "F"]
    ok = [x for x in index if x["condition"] == "P_ok"]
    print(f"\n=== generated {n_generated} trajectories in {time.time()-t0:.0f}s ===")
    print(f"  successes: {sum(1 for x in index if x['condition']=='S')}")
    print(f"  verified failures: {len(fails)}")
    print(f"  perturbed-but-still-successful (H2 controls): {n_still_success}")
    print(f"  skipped instances (baseline replay failed): {n_discarded}")
    if fails:
        d = np.array([x["displacement_m"] for x in fails])
        print(f"  failure displacement: min {d.min():.3f} m, median {np.median(d):.3f} m, max {d.max():.3f} m")
    print(f"  index -> {args.out/'index.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
