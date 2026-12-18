#!/usr/bin/env python3
"""Where does replay noise come from? (rebuttal)

`replay_noise.py` shows that the same commands from the same restored state can
end differently. LIBERO's reset re-samples where fixtures go and writes that into
the model, which set_init_state does not touch. It also draws a new arm pose, which
robosuite's controller could keep as its null-space reference (`initial_joint`).

Each chosen point is replayed under conditions that hold one of these fixed:

  unseeded   as every generation run does: no seeding before the reset
  seeded     np.random re-seeded before the reset, twice per seed. If nothing else
             is random, two replays with a seed match exactly.
  pinned     different seeds, but the reference set to the restored pose after
             set_init_state. If the reference is the only way the reset's noise
             reaches the dynamics, these match exactly too.

`--conditions freeze`, with different seeds and the first replay's values copied
back after each reset:

  fixtures_frozen   model.body_pos and model.body_quat
  all_frozen        those and the controller's reference

The results reject the reference: it does not change with the seed at all. Holding
the fixtures makes every Spatial and Goal replay bit-identical. Object has no moving
fixtures, and there it is seeding that makes replays identical.

Points come from replay_noise's output: those that disagreed across replays, with
a few that did not as controls. Nothing here renders. One JSON line per point.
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

CONDITIONS = [("unseeded", None, False), ("unseeded", None, False),
              ("seed_0", 0, False), ("seed_0", 0, False),
              ("seed_1", 1, False), ("seed_1", 1, False),
              ("pinned", 10, True), ("pinned", 11, True), ("pinned", 12, True)]
FREEZE_CONDITIONS = [("unseeded", None, False), ("unseeded", None, False),
                     ("fixtures_frozen", 20, False), ("fixtures_frozen", 21, False),
                     ("fixtures_frozen", 22, False),
                     ("all_frozen", 30, True), ("all_frozen", 31, True), ("all_frozen", 32, True)]


def replay_once(h, task_id, init_state, actions, seed, pin, frozen=None):
    """LiberoHarness.replay without frames, with the interventions.

    `frozen` is a dict: empty on a condition's first replay, which fills it from
    its own reset; each later replay copies those values back. With `frozen`, `pin`
    means freezing the controller's reference as well.
    """
    env = h._make_env(task_id)
    if seed is not None:
        env.seed(seed)
    env.reset()
    if frozen is not None:
        model = env.env.sim.model
        if not frozen:
            frozen["body_pos"] = np.array(model.body_pos)
            frozen["body_quat"] = np.array(model.body_quat)
        model.body_pos[:] = frozen["body_pos"]
        model.body_quat[:] = frozen["body_quat"]
    env.set_init_state(init_state)
    ctrl = env.env.robots[0].controller
    restored = np.array(ctrl.sim.data.qpos[ctrl.qpos_index])
    gap = float(np.abs(np.asarray(ctrl.initial_joint) - restored).max())
    if frozen is not None:
        if pin:
            ctrl.initial_joint = frozen.setdefault("initial_joint", np.array(ctrl.initial_joint)).copy()
    elif pin:
        ctrl.initial_joint = restored.copy()
    success, ee = False, []
    for a in actions:
        obs, _, done, _ = env.step(a.tolist() if isinstance(a, np.ndarray) else a)
        ee.append(np.asarray(obs["robot0_eef_pos"]))
        success = success or bool(done)
    success = bool(env.check_success()) or success
    return {"success": int(success), "ee": np.stack(ee), "objects": h.object_positions(),
            "reference_gap_rad": gap}


def change(a, b):
    """Largest difference between two replays: end-effector path and final object positions."""
    ee = float(np.abs(a["ee"] - b["ee"]).max())
    names = a["objects"].keys() & b["objects"].keys()
    obj = max((float(np.abs(np.asarray(a["objects"][n]) - np.asarray(b["objects"][n])).max())
               for n in names), default=0.0)
    return ee, obj


def choose(rows, n_noisy, n_stable, rng):
    noisy, stable = [], []
    for r in rows:
        for pt in r["points"]:
            reps = pt["same_env"] + pt["fresh_env"]
            (noisy if len(set(reps)) > 1 else stable).append((r, pt))
    pick = lambda pool, n: [pool[i] for i in rng.permutation(len(pool))[:n]]  # noqa: E731
    return pick(noisy, n_noisy) + pick(stable, n_stable)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="LIBERO")
    p.add_argument("--suite", required=True)
    p.add_argument("--datasets", required=True)
    p.add_argument("--noise-dir", type=Path, default=Path("results/replay_noise"))
    p.add_argument("--n-noisy", type=int, default=14)
    p.add_argument("--n-stable", type=int, default=4)
    p.add_argument("--n-demos", type=int, default=5)
    p.add_argument("--conditions", choices=["seed", "freeze"], default="seed")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-minutes", type=float, default=54.0)
    args = p.parse_args()
    conditions = CONDITIONS if args.conditions == "seed" else FREEZE_CONDITIONS

    ensure_libero_config(args.repo)
    h = LiberoHarness(suite=args.suite)
    spec = PERTURB_SPECS["terminal_offset"]
    rows = [json.loads(x) for f in sorted(args.noise_dir.glob(f"{args.suite}_*.jsonl"))
            for x in f.read_text().splitlines() if x.strip()]
    points = choose(rows, args.n_noisy, args.n_stable, np.random.default_rng(0))
    # Grouped by task: rebuilding an env is the slow part.
    points.sort(key=lambda x: (x[0]["task_id"], x[0]["demo"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {(r["task_id"], r["demo"], r["kind"], r["m"]) for r in map(json.loads, args.out.open())}
    t0 = time.time()
    for r, pt in points:
        k = (r["task_id"], r["demo"], pt["kind"], pt["m"])
        if k in done:
            continue
        if (time.time() - t0) / 60 > args.max_minutes:
            print("time budget reached; rerun to resume", flush=True)
            return 0
        task_id = r["task_id"]
        demos = {d.demo_id: d for d in h.load_demos(task_id, args.datasets, n=args.n_demos)}
        d = demos[r["demo"]]
        base = h.replay(task_id, d.init_state, d.actions, render=False)
        pert = spec["apply"](ActionRollout(d.actions, base.ee_path), float(pt["m"]))
        first, runs, frozen = {}, [], {}
        for name, seed, pin in conditions:
            res = replay_once(h, task_id, d.init_state, pert, seed, pin,
                              frozen.setdefault(name, {}) if name.endswith("frozen") else None)
            ee_c, obj_c = change(first.setdefault(name, res), res)
            runs.append({"condition": name, "seed": seed, "success": res["success"],
                         "ee_change_m": ee_c, "object_change_m": obj_c,
                         "reference_gap_rad": res["reference_gap_rad"]})
        out = {"suite": args.suite, "task_id": task_id, "demo": r["demo"], "kind": pt["kind"],
               "m": pt["m"], "earlier_replays": pt["same_env"] + pt["fresh_env"], "runs": runs}
        with args.out.open("a") as f:
            f.write(json.dumps(out) + "\n")
        summary = {name: [x["success"] for x in runs if x["condition"] == name]
                   for name in dict.fromkeys(c[0] for c in conditions)}
        print(f"  t{task_id} {r['demo']} {pt['kind']} m={pt['m']:.3f}: {summary} ({time.time() - t0:.0f}s)", flush=True)
    h.close()
    print("SEED_CHECK complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
