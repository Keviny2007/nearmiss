#!/usr/bin/env python3
"""Render final frames of one instance at a few boundary multiples, for the overview figure.

Same construction as scripts/generate/generate_scripted.py (same offset, same bisection,
same `check_success()` verdict), but only a handful of rungs and at a higher
resolution, since these frames are for reading rather than scoring.

Writes results/overview_frames/<task>_<demo>_<rung>.png and an index.json that
records each frame's multiple, verdict and displacement.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from nearmiss.envs.base import force_egl  # noqa: E402

force_egl()

from nearmiss.boundary import PERTURB_SPECS, ActionRollout as _R, find_boundary  # noqa: E402
from nearmiss.envs.libero import LiberoHarness, ensure_libero_config  # noqa: E402
from nearmiss.envs.targets import obj_of_interest, target_offset  # noqa: E402

# S, one moved-but-successful rung, one near-miss and one gross failure.
MULTIPLES = [0.5, 0.75, 1.15, 1.35, 2.5, 4.0]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="LIBERO")
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--datasets", default="data/libero_hdf5/libero_spatial")
    p.add_argument("--task-ids", type=int, nargs="+", required=True)
    p.add_argument("--n-demos", type=int, default=3)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--cameras", nargs="+", default=["agentview", "frontview"])
    p.add_argument("--out", type=Path, default=Path("results/overview_frames"))
    args = p.parse_args()

    from PIL import Image

    ensure_libero_config(args.repo)
    args.out.mkdir(parents=True, exist_ok=True)
    spec = PERTURB_SPECS["terminal_offset"]
    index = []

    # The bisection is camera independent, so run it once on the first harness
    # and reuse the boundary for the other cameras.
    harnesses = {c: LiberoHarness(suite=args.suite, image_size=args.size, camera=c) for c in args.cameras}
    first = harnesses[args.cameras[0]]
    for task_id in args.task_ids:
        task = first.tasks()[task_id]
        pair = obj_of_interest(first.bddl_path(task_id))
        print(f"=== task {task_id}: {task!r}", flush=True)
        for d in first.load_demos(task_id, args.datasets, n=args.n_demos):
            base = first.replay(task_id, d.init_state, d.actions, render=False)
            if not base.success:
                print(f"  {d.demo_id}: baseline replay failed, skipped", flush=True)
                continue
            b = find_boundary(first, task_id, d, base, spec)
            if b is None:
                print(f"  {d.demo_id}: no flip, skipped", flush=True)
                continue
            rungs = [("S", 0.0)] + [(f"x{m:g}", m) for m in MULTIPLES]
            for cam, h in harnesses.items():
                for name, m in rungs:
                    acts = d.actions if m == 0 else spec["apply"](_R(d.actions, base.ee_path), b * m)
                    r = h.replay(task_id, d.init_state, acts)
                    stem = f"t{task_id}_{d.demo_id}_{cam}_{name}"
                    Image.fromarray(r.frames[-1]).save(args.out / f"{stem}.png")
                    index.append({"file": f"{stem}.png", "task_id": task_id, "task": task,
                                  "demo": d.demo_id, "camera": cam, "multiple": m, "boundary": b,
                                  "success": bool(r.success),
                                  # Bowl centre to plate centre, horizontal; LIBERO's On() needs < 3 cm.
                                  "target_offset_m": target_offset(r.object_pos, pair),
                                  "displacement_m": float(np.linalg.norm(r.ee_path[-1] - base.ee_path[-1]))})
                    print(f"  {stem}: success={r.success} offset={index[-1]['target_offset_m']}", flush=True)
            (args.out / "index.json").write_text(json.dumps(index, indent=1))
    for h in harnesses.values():
        h.close()
    print(f"wrote {len(index)} frames to {args.out}")
    return 0 if index else 1


if __name__ == "__main__":
    raise SystemExit(main())
