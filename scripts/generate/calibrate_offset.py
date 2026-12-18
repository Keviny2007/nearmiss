#!/usr/bin/env python3
"""Map offset magnitude onto actual displacement and predicate flips (§4.1a).

The gate check found that offsets up to 0.1 applied over the last 20% of the
episode never flipped the predicate. Two candidate reasons, and they need
different fixes, so measure rather than guess:

  (a) the intervention barely moves the object — the offset is in normalized
      action units and does not accumulate over a short window; or
  (b) the object moves but LIBERO's plate is large enough that it still lands
      on target, so the predicate is genuinely satisfied.

This sweeps ramp start and magnitude, and for each reports the terminal
end-effector displacement against the unperturbed baseline alongside the
simulator's verdict. If displacement is tiny, it is (a). If displacement is
several centimetres and success holds, it is (b) — and the useful near-miss
band starts wherever the flip happens.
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


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="LIBERO")
    p.add_argument("--datasets", default="data/libero_hdf5/libero_spatial")
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--n-demos", type=int, default=3)
    p.add_argument("--ramp-starts", type=float, nargs="*", default=[0.8, 0.5, 0.2])
    p.add_argument("--magnitudes", type=float, nargs="*", default=[0.05, 0.1, 0.2, 0.4, 0.8])
    args = p.parse_args()

    ensure_libero_config(args.repo)
    h = LiberoHarness(suite=args.suite)
    demos = h.load_demos(args.task_id, args.datasets, n=args.n_demos)
    print(f"task {args.task_id}: {h.tasks()[args.task_id]!r}")
    print(f"{len(demos)} demos\n")

    baselines = {}
    for d in demos:
        b = h.replay(args.task_id, d.init_state, d.actions, render=False)
        baselines[d.demo_id] = b
        print(f"  baseline {d.demo_id}: success={b.success} final_ee={np.round(b.ee_path[-1], 3)}")

    print()
    print(f"{'ramp':>6} {'magn':>6} {'flipped/n':>10} {'mean|Δee|(m)':>14} {'max|Δee|(m)':>13}")
    print("-" * 56)

    results = []
    for rs in args.ramp_starts:
        for mag in args.magnitudes:
            flips, disps = 0, []
            for d in demos:
                base = baselines[d.demo_id]
                pert = terminal_position_offset(
                    _R(d.actions, base.ee_path), mag, ramp_start_frac=rs
                )
                r = h.replay(args.task_id, d.init_state, pert, render=False)
                disps.append(float(np.linalg.norm(r.ee_path[-1] - base.ee_path[-1])))
                if base.success and not r.success:
                    flips += 1
            results.append((rs, mag, flips, len(demos), float(np.mean(disps)), float(np.max(disps))))
            print(f"{rs:>6.2f} {mag:>6.2f} {flips:>6}/{len(demos):<3} "
                  f"{np.mean(disps):>14.4f} {np.max(disps):>13.4f}")

    h.close()

    print()
    flipped = [r for r in results if r[2] > 0]
    if not flipped:
        biggest = max(results, key=lambda r: r[4])
        print(f"NOTHING FLIPPED. Largest mean displacement {biggest[4]:.4f} m "
              f"at ramp={biggest[0]}, magnitude={biggest[1]}.")
        if biggest[4] < 0.02:
            print("Displacement is tiny -> the intervention is not moving the object.")
            print("The offset is being absorbed; try an earlier ramp or a different")
            print("intervention (e.g. perturb the grasp pose, not the transport).")
        else:
            print("The object moves several cm and the predicate still holds -> the")
            print("goal region is large. Push magnitudes higher to find the boundary;")
            print("the near-miss band is just inside wherever it flips.")
        return 1

    first = min(flipped, key=lambda r: r[4])
    print(f"FLIPS FOUND. Smallest displacement that flips the predicate: "
          f"{first[4]:.4f} m (ramp={first[0]}, magnitude={first[1]}, {first[2]}/{first[3]} demos).")
    print("The near-miss band is the magnitudes just above this boundary — where the")
    print("predicate fails but the trajectory still looks like a completed placement.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
