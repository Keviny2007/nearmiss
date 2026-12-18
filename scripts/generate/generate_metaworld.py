#!/usr/bin/env python3
"""Generate the Meta-World replication pool (the second-simulator box).

Same construction as the LIBERO scripted arm, ported against what
scripts/generate/probe_metaworld.py measured rather than remembered APIs: scripted
expert policies supply verified successes (no demos needed), replay from a
seeded env is exactly deterministic (0.0 m object drift over a full episode),
and `terminal_position_offset` on the 4-dof [dx, dy, dz, gripper] actions
flips Meta-World's own success predicate.

The two §4.1 invariants carry over unchanged: magnitude 0 reproduces the
parent trajectory, and the simulator's verdict — the final-step
`info['success']`, after a settle tail — assigns every label. The predicate
here is a different codebase's distance threshold on a different robot in a
different scene family; that independence is the point of the box.

Scope (deliberate, per the time-box): five placement tasks, the
terminal-offset family only, H1 only. The pool writes the standard index
schema so `score_ladder_scripted.py` runs on it unchanged.

Run in .venv-mw with MUJOCO_GL=egl.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from nearmiss.perturb import terminal_position_offset  # noqa: E402

# Meta-World has no canonical language annotations, so the instruction each
# judge sees is authored here, once, and recorded in the index.
TASKS: list[tuple[str, str]] = [
    ("pick-place-v3", "pick up the cylinder and place it at the goal position"),
    ("push-v3", "push the cylinder to the goal position"),
    ("shelf-place-v3", "pick up the block and place it on the shelf at the goal position"),
    ("soccer-v3", "push the soccer ball into the goal"),
    ("sweep-into-v3", "sweep the cube into the hole"),
]

BOUNDARY_MULTIPLIERS = [0.25, 0.5, 0.75, 1.0, 1.15, 1.35, 1.7, 2.5, 4.0]
SEARCH_ITERS = 6
KEEP_FRAMES = 16
MAX_STEPS = 200
SETTLE_STEPS = 10  # zero-action tail so a transient success cannot decide the label
RAMP_START = 0.5
BISECT_LO, BISECT_HI = 0.02, 1.5  # normalized action units


def make_env(name: str, seed: int, render: bool):
    import gymnasium as gym

    kwargs = {"env_name": name, "seed": seed}
    if render:
        kwargs.update(render_mode="rgb_array", camera_name="corner2",
                      width=256, height=256)
        try:
            return gym.make("Meta-World/MT1", **kwargs)
        except TypeError:
            # older wrapper without size kwargs
            kwargs.pop("width", None), kwargs.pop("height", None)
    return gym.make("Meta-World/MT1", **kwargs)


def policy_for(name: str):
    from metaworld import policies

    pol = "Sawyer" + "".join(w.capitalize() for w in name.replace("-", " ").split()) + "Policy"
    return getattr(policies, pol)()


class Result:
    def __init__(self, actions, ee_path, frames, success, obj_pos, target_pos):
        self.actions, self.ee_path, self.frames = actions, ee_path, frames
        self.success, self.obj_pos, self.target_pos = success, obj_pos, target_pos


def rollout(name: str, seed: int, policy=None, actions=None, render=False) -> Result:
    """One episode from a fresh seeded env — the replay contract the probe verified."""
    env = make_env(name, seed, render)
    try:
        obs, _ = env.reset()
        acts, ee, frames, success = [], [], [], False
        term = trunc = False
        info: dict = {}
        n = len(actions) if actions is not None else MAX_STEPS
        for t in range(n):
            a = np.asarray(actions[t] if actions is not None else policy.get_action(obs),
                           dtype=float)
            obs, _, term, trunc, info = env.step(a)
            acts.append(a)
            ee.append(np.asarray(obs[:3], dtype=float))  # tcp position leads the obs vector
            if render:
                # MuJoCo offscreen renders are vertically flipped, here as in
                # LIBERO. Unflipped frames scored all three Qwen rungs at
                # chance on BOTH bands — a textbook instrument failure, caught
                # by looking at the images before believing the numbers.
                frames.append(np.asarray(env.render())[::-1])
            if actions is None and info.get("success", 0) > 0.5:
                break
            if term or trunc:
                break
        # Settle, then let the final state decide: an object still in flight at
        # the last policy step must not be labelled by a transient. A finished
        # episode (term/trunc) cannot be stepped further and keeps its verdict.
        for _ in range(SETTLE_STEPS):
            if term or trunc:
                break
            obs, _, term, trunc, info = env.step(np.zeros(4))
            if render:
                # MuJoCo offscreen renders are vertically flipped, here as in
                # LIBERO. Unflipped frames scored all three Qwen rungs at
                # chance on BOTH bands — a textbook instrument failure, caught
                # by looking at the images before believing the numbers.
                frames.append(np.asarray(env.render())[::-1])
        u = env.unwrapped
        return Result(np.array(acts), np.array(ee),
                      np.stack(frames) if frames else np.empty((0, 256, 256, 3), np.uint8),
                      bool(info.get("success", 0) > 0.5),
                      np.asarray(u._get_pos_objects(), dtype=float)[:3],
                      np.asarray(u._target_pos, dtype=float))
    finally:
        env.close()


def subsample(frames: np.ndarray, n: int) -> np.ndarray:
    if len(frames) == 0:
        return frames
    idx = np.unique(np.linspace(0, len(frames) - 1, min(n, len(frames))).round().astype(int))
    idx[-1] = len(frames) - 1
    return frames[idx]


def find_boundary(name, seed, base: Result) -> float | None:
    lo, hi = BISECT_LO, BISECT_HI
    if rollout(name, seed, actions=terminal_position_offset(base, hi, ramp_start_frac=RAMP_START)).success:
        return None  # even the largest offset succeeds — nothing to bracket
    for _ in range(SEARCH_ITERS):
        mid = 0.5 * (lo + hi)
        pert = terminal_position_offset(base, mid, ramp_start_frac=RAMP_START)
        if rollout(name, seed, actions=pert).success:
            lo = mid
        else:
            hi = mid
    return hi


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/scripted/metaworld"))
    p.add_argument("--n-seeds", type=int, default=12)
    p.add_argument("--tasks", nargs="*", default=None)
    args = p.parse_args()

    tasks = [(n, d) for n, d in TASKS if args.tasks is None or n in args.tasks]
    args.out.mkdir(parents=True, exist_ok=True)
    index: list[dict] = []
    t0 = time.time()
    n_gen = n_skip = n_pok = 0

    def flush():
        (args.out / "index.json").write_text(json.dumps(index, indent=1))

    for task_id, (name, desc) in enumerate(tasks):
        print(f"\n=== task {task_id}: {name} ({desc!r}) ===", flush=True)
        policy = policy_for(name)
        for seed in range(args.n_seeds):
            base = rollout(name, seed, policy=policy, render=True)
            if not base.success:
                print(f"  s{seed}: scripted policy failed — skipping instance", flush=True)
                n_skip += 1
                continue

            # Identity check (§4.1 invariant 1): replaying the recorded actions
            # must reproduce the verdict. The probe showed 0.0 m drift; this
            # guards every instance rather than trusting five probes forever.
            replay = rollout(name, seed, actions=base.actions)
            if not replay.success:
                print(f"  s{seed}: replay did not reproduce success — skipping", flush=True)
                n_skip += 1
                continue

            sid = f"mw{task_id}_s{seed}_S"
            np.savez_compressed(args.out / f"{sid}.npz", frames=subsample(base.frames, KEEP_FRAMES))
            index.append({
                "traj_id": sid, "task_id": task_id, "task": desc, "demo": f"s{seed}",
                "env": name, "condition": "S", "magnitude": 0.0, "displacement_m": 0.0,
                "perturbation": "terminal_offset", "units": "action",
                "target_offset_m": float(np.linalg.norm(base.obj_pos - base.target_pos)),
                "success": True, "n_steps": int(len(base.actions)),
            })
            n_gen += 1

            boundary = find_boundary(name, seed, base)
            if boundary is None:
                print(f"  s{seed}: no magnitude flips the predicate — skipping", flush=True)
                n_skip += 1
                continue

            for mult in BOUNDARY_MULTIPLIERS:
                mag = boundary * mult
                pert = terminal_position_offset(base, mag, ramp_start_frac=RAMP_START)
                r = rollout(name, seed, actions=pert, render=True)
                if r.success:
                    n_pok += 1
                tid = f"mw{task_id}_s{seed}_x{mult:g}"
                np.savez_compressed(args.out / f"{tid}.npz", frames=subsample(r.frames, KEEP_FRAMES))
                index.append({
                    "traj_id": tid, "task_id": task_id, "task": desc, "demo": f"s{seed}",
                    "env": name, "condition": "P_ok" if r.success else "F",
                    "magnitude": float(mag), "boundary": float(boundary),
                    "boundary_multiple": mult, "perturbation": "terminal_offset",
                    "units": "action",
                    "displacement_m": float(np.linalg.norm(r.obj_pos - base.obj_pos)),
                    "target_offset_m": float(np.linalg.norm(r.obj_pos - r.target_pos)),
                    "success": bool(r.success), "n_steps": int(len(pert)),
                })
                n_gen += 1
            print(f"  s{seed}: boundary {boundary:.3f}, "
                  f"{sum(1 for x in index if x['demo']==f's{seed}' and x['task_id']==task_id)} kept "
                  f"({time.time()-t0:.0f}s)", flush=True)
            flush()
        flush()

    fails = [x for x in index if x["condition"] == "F"]
    near = [x for x in fails if x.get("boundary_multiple", 9) <= 1.35]
    print(f"\n=== generated {n_gen} trajectories in {time.time()-t0:.0f}s ===")
    print(f"  successes: {sum(1 for x in index if x['condition']=='S')}  "
          f"failures: {len(fails)} ({len(near)} near-band)  P_ok: {n_pok}  skipped: {n_skip}")
    if fails:
        d = np.array([x["target_offset_m"] for x in fails])
        print(f"  failure object-to-goal: min {d.min():.3f} median {np.median(d):.3f} "
              f"max {d.max():.3f} m")
    print(f"  index -> {args.out/'index.json'}")
    return 0 if index else 1


if __name__ == "__main__":
    raise SystemExit(main())
