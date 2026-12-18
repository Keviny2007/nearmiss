#!/usr/bin/env python3
"""Does the offset intervention actually displace the object? (§10 failure mode 3)

The contact sheet raised a specific worry: in the "near-miss" renders the bowl
still looks like it is sitting on the plate, and what visibly changes is the arm
pose. If the predicate is flipping for an incidental reason — the gripper
resting on the bowl, the arm nudging the plate — then the intervention is not
producing a placement error at all, and every number from this arm would be
measuring the wrong thing.

So read the simulator's object poses directly instead of inferring from pixels:
where is the bowl, where is the plate, and how far apart are they in each
condition? A real near-miss must show the bowl displaced from the plate by
roughly the commanded offset, with the gripper open and clear.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


from nearmiss.envs.base import force_egl  # noqa: E402

force_egl()

from nearmiss.envs.libero import LiberoHarness, ensure_libero_config  # noqa: E402
from nearmiss.perturb import terminal_position_offset  # noqa: E402


class _R:
    def __init__(self, actions, ee_path):
        self.actions = actions
        self.ee_path = ee_path


def body_positions(env) -> dict[str, np.ndarray]:
    sim = env.sim
    out = {}
    for i in range(sim.model.nbody):
        name = sim.model.body_id2name(i)
        if name:
            out[name] = np.array(sim.data.body_xpos[i])
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="LIBERO")
    p.add_argument("--datasets", default="data/libero_hdf5/libero_spatial")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--n-demos", type=int, default=3)
    p.add_argument("--mults", type=float, nargs="*", default=[1.0, 1.7, 4.0])
    args = p.parse_args()

    ensure_libero_config(args.repo)
    h = LiberoHarness()
    demos = h.load_demos(args.task_id, args.datasets, n=args.n_demos)
    print(f"task: {h.tasks()[args.task_id]!r}\n")

    # What objects exist? Print once so the names are not guessed.
    base = h.replay(args.task_id, demos[0].init_state, demos[0].actions, render=False)
    bodies = body_positions(h._env)
    interesting = {k: v for k, v in bodies.items()
                   if not k.startswith(("robot", "gripper", "world", "table", "mount", "controller"))}
    print("bodies in scene:")
    for k, v in interesting.items():
        print(f"  {k:<34} {np.round(v, 3)}")

    bowl = next((k for k in interesting if "bowl" in k.lower()), None)
    plate = next((k for k in interesting if "plate" in k.lower() and "ramekin" not in k.lower()), None)
    print(f"\ntracking bowl={bowl!r} plate={plate!r}")
    if bowl is None or plate is None:
        print("could not identify bowl/plate — inspect the list above")
        return 1

    print()
    print(f"{'demo':>8} {'cond':>8} {'success':>8} {'bowl-plate xy (m)':>19} {'bowl z (m)':>11} {'Δbowl vs S (m)':>15}")
    print("-" * 78)

    for d in demos:
        b = h.replay(args.task_id, d.init_state, d.actions, render=False)
        pos = body_positions(h._env)
        s_bowl, s_plate = pos[bowl], pos[plate]
        s_xy = float(np.linalg.norm(s_bowl[:2] - s_plate[:2]))
        print(f"{d.demo_id:>8} {'S':>8} {str(b.success):>8} {s_xy:>19.4f} {s_bowl[2]:>11.4f} {'-':>15}")

        # find this instance's boundary the same way generation does
        lo, hi = 0.05, 1.2
        for _ in range(6):
            mid = 0.5 * (lo + hi)
            pert = terminal_position_offset(_R(d.actions, b.ee_path), mid, ramp_start_frac=0.5)
            if h.replay(args.task_id, d.init_state, pert, render=False).success:
                lo = mid
            else:
                hi = mid
        boundary = hi

        for m in args.mults:
            pert = terminal_position_offset(_R(d.actions, b.ee_path), boundary * m, ramp_start_frac=0.5)
            r = h.replay(args.task_id, d.init_state, pert, render=False)
            pos = body_positions(h._env)
            f_bowl, f_plate = pos[bowl], pos[plate]
            xy = float(np.linalg.norm(f_bowl[:2] - f_plate[:2]))
            moved = float(np.linalg.norm(f_bowl - s_bowl))
            print(f"{d.demo_id:>8} {'x'+format(m,'g'):>8} {str(r.success):>8} "
                  f"{xy:>19.4f} {f_bowl[2]:>11.4f} {moved:>15.4f}")
        print()

    h.close()
    print("Interpretation: for a genuine near-miss the bowl must move away from the")
    print("plate by roughly the commanded offset. If bowl-plate distance barely changes")
    print("while the predicate flips, the intervention is not producing a placement")
    print("error and this arm is measuring an artifact.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
