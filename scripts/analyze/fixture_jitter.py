#!/usr/bin/env python3
"""How much does LIBERO's reset move the scene, once the saved state is restored? (rebuttal)

`_reset_internal` re-samples where fixtures go and writes that into the model
(`model.body_pos`, `model.body_quat`). A demonstration's saved state holds qpos and
qvel only, so `set_init_state` restores the movable objects and the arm but leaves
each fixture wherever this reset put it, and it stays there for the whole replay.

For each task this resets RESETS times to one demonstration's initial state and
records, for every body: how far it moved across resets, in centimetres and in
pixels through the camera, and how far the rendered first frame differs between
resets. The last is the floor under any image comparison of two rollouts, in the
same units as perceptibility.py. Bodies that do not move are left out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nearmiss.envs.base import force_egl

force_egl()

from nearmiss.envs.libero import LiberoHarness, ensure_libero_config  # noqa: E402

RESETS = 8
CHANGED_LEVELS = 25  # as perceptibility.py


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="LIBERO")
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal"])
    p.add_argument("--datasets-root", type=Path, default=Path("data/libero_hdf5"))
    p.add_argument("--out", type=Path, default=Path("results/fixture_jitter.json"))
    args = p.parse_args()

    from robosuite.utils.camera_utils import get_camera_transform_matrix

    ensure_libero_config(args.repo)
    out = {}
    for suite in args.suites:
        h = LiberoHarness(suite=suite)
        out[suite] = {}
        for task_id in range(h.suite.n_tasks):
            d = h.load_demos(task_id, str(args.datasets_root / suite), n=1)[0]
            env = h._make_env(task_id)
            sim = env.env.sim
            positions, frames = [], []
            for _ in range(RESETS):
                env.reset()
                obs = env.set_init_state(d.init_state)
                sim = env.env.sim  # a hard reset builds a new sim
                positions.append(np.array(sim.data.body_xpos))
                frames.append(np.asarray(obs[f"{h.camera}_image"])[::-1].astype(np.int32))
            names = [sim.model.body_id2name(i) for i in range(sim.model.nbody)]
            M = get_camera_transform_matrix(sim, h.camera, h.image_size, h.image_size)
            pos = np.stack(positions)  # resets, bodies, xyz
            spread = (pos.max(0) - pos.min(0))  # bodies, xyz
            hom = np.concatenate([pos, np.ones((*pos.shape[:2], 1))], axis=-1)
            uvw = hom @ M.T
            uv = uvw[..., :2] / uvw[..., 2:]
            uv_spread = np.linalg.norm(uv.max(0) - uv.min(0), axis=-1)
            moved = np.linalg.norm(spread, axis=-1)
            # Arm links move too: the reset's joint noise is restored by the saved state,
            # so anything still moving here is a fixture.
            order = np.argsort(-moved)
            top = [{"body": names[i], "moved_cm": float(moved[i] * 100), "moved_px": float(uv_spread[i])}
                   for i in order if moved[i] > 1e-6][:12]
            diffs = [np.abs(frames[a] - frames[b]) for a in range(RESETS) for b in range(a + 1, RESETS)]
            out[suite][str(task_id)] = {
                "language": h.suite.get_task(task_id).language, "bodies_moved": top,
                "n_bodies_moved": int((moved > 1e-6).sum()),
                "largest_moved_cm": float(moved.max() * 100),
                "largest_moved_px": float(uv_spread[order[0]]),
                "frame_mean_abs_diff": float(np.mean([x.mean() for x in diffs])),
                "frame_changed_frac": float(np.mean([(x.max(-1) > CHANGED_LEVELS).mean() for x in diffs])),
            }
            t = out[suite][str(task_id)]
            print(f"{suite} {task_id}: moved {t['n_bodies_moved']} bodies, largest {t['largest_moved_cm']:.2f} cm "
                  f"/ {t['largest_moved_px']:.1f} px; frames differ {t['frame_mean_abs_diff']:.2f} levels", flush=True)
        h.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"-> {args.out}", flush=True)
    print("JITTER_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
