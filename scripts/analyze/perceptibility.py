#!/usr/bin/env python3
"""How much does a near-miss change the image? (rebuttal, for a reviewer's question)

A reviewer asked whether the centimetre offsets are perceptible at the resolution
used. This measures, for every perturbed rollout against its own instance's
unperturbed success:

  * manipulated object: how far the object the task is about moved, in centimetres
    and in image pixels through the camera's projection, for tasks whose BDDL
    declares a (manipulated, goal) pair.
  * largest shift: the largest move over all task objects. Every task has this,
    including those with no placement target, but on small perturbations it can
    be some other body (a drawer, a burner plate) rather than the task's object.
  * image change: mean absolute difference between the two final frames over all
    pixels and channels, and the fraction of pixels whose largest channel changes
    by more than CHANGED_LEVELS. These include the arm, which also ends elsewhere.
  * for near-band failures, the same shifts against the same instance's rollout at
    0.75x the boundary, which still succeeds: how far apart "just inside" and "just
    outside" actually are.

The camera matrix comes from the simulator, one env per task, which is the only
reason this needs a GPU node (LIBERO builds its env through EGL). Everything else
reads the saved frames and positions; nothing is re-simulated.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from nearmiss.config import NEAR_MAX_MULT
from nearmiss.envs.base import force_egl

force_egl()

from nearmiss.envs.libero import LiberoHarness, ensure_libero_config  # noqa: E402
from nearmiss.envs.targets import obj_of_interest, resolve_body  # noqa: E402

POOLS = {s: [s, f"{s}_ext"] for s in ("libero_spatial", "libero_object", "libero_goal")}
CHANGED_LEVELS = 25  # of 255, about 10%: well above render noise, well below an object edge
WINDOW = 3           # half-width in pixels of the projection check's window


def camera_matrix(h: LiberoHarness, task_id: int) -> np.ndarray:
    from robosuite.utils.camera_utils import get_camera_transform_matrix

    env = h._make_env(task_id)
    env.reset()
    return get_camera_transform_matrix(env.sim, h.camera, h.image_size, h.image_size)


def project(M: np.ndarray, p) -> np.ndarray:
    """World point to (col, row) in pixels of the rendered image."""
    v = M @ np.array([p[0], p[1], p[2], 1.0])
    return v[:2] / v[2]


def body_shift(a: dict, b: dict, M: np.ndarray, name: str) -> tuple[float, float]:
    """(cm, pixels) one body moved between two rollouts."""
    cm = float(np.linalg.norm(np.array(a[name]) - np.array(b[name]))) * 100
    px = float(np.linalg.norm(project(M, a[name]) - project(M, b[name])))
    return cm, px


def largest_shift(a: dict, b: dict, M: np.ndarray) -> dict:
    """The largest move over the bodies both rollouts have.

    `cm` is the largest world move, `px` the largest image move, and `px_body_cm`
    the world move of the body behind `px`, so that px / px_body_cm is a real scale.
    """
    out = {"cm": 0.0, "px": 0.0, "body": None, "px_body_cm": 0.0}
    for name in a.keys() & b.keys():
        cm, px = body_shift(a, b, M, name)
        out["cm"] = max(out["cm"], cm)
        if px > out["px"]:
            out["px"], out["body"], out["px_body_cm"] = px, name, cm
    return out


def final_frame(root: Path, traj_id: str) -> np.ndarray:
    return np.load(root / f"{traj_id}.npz")["frames"][-1].astype(np.int32)


def window_changed(mask: np.ndarray, col: float, row: float) -> float | None:
    """Share of changed pixels in a small window at a point, or None if it is off-image."""
    c, r = int(round(col)), int(round(row))
    if not (0 <= c < mask.shape[1] and 0 <= r < mask.shape[0]):
        return None
    return float(mask[max(r - WINDOW, 0): r + WINDOW + 1, max(c - WINDOW, 0): c + WINDOW + 1].mean())


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="LIBERO")
    p.add_argument("--data-root", type=Path, default=Path("data/scripted"))
    p.add_argument("--out", type=Path, default=Path("results/perceptibility.json"))
    p.add_argument("--suites", nargs="+", default=list(POOLS))
    p.add_argument("--limit", type=int, default=None, help="smoke: first N instances per pool")
    args = p.parse_args()

    ensure_libero_config(args.repo)
    rows, cameras, checks = [], {}, {}
    for suite in args.suites:
        h = LiberoHarness(suite=suite)
        cameras[suite] = {}
        pairs = {}
        # Projection check: a moved object's old and new positions should be on pixels
        # that changed, far more than the same window at the mirrored column.
        check = {"direct": [], "row_flipped": [], "mirrored_column_null": []}
        for pool in POOLS[suite]:
            root = args.data_root / pool
            index = json.loads((root / "index.json").read_text())
            by = defaultdict(list)
            for r in index:
                by[(r["task_id"], r["demo"])].append(r)
            keys = sorted(by)[: args.limit] if args.limit else sorted(by)
            n_before = len(rows)
            for task_id, demo in keys:
                recs = by[(task_id, demo)]
                s = next((r for r in recs if r["condition"] == "S"), None)
                if s is None:
                    continue
                if task_id not in cameras[suite]:
                    cameras[suite][task_id] = camera_matrix(h, task_id)
                    pairs[task_id] = obj_of_interest(h.bddl_path(task_id))
                    print(f"{suite} task {task_id}: camera ready, pair {pairs[task_id]}", flush=True)
                M = cameras[suite][task_id]
                pair = pairs[task_id]
                obj = resolve_body(s["object_pos"], pair[0]) if pair else None
                s_final = final_frame(root, s["traj_id"])
                ok75 = next((r for r in recs if r["condition"] == "P_ok"
                             and r.get("boundary_multiple") == 0.75), None)
                for r in recs:
                    if r["condition"] not in ("F", "P_ok"):
                        continue
                    mult = r.get("boundary_multiple")
                    big = largest_shift(s["object_pos"], r["object_pos"], M)
                    d = np.abs(final_frame(root, r["traj_id"]) - s_final)
                    mask = d.max(axis=-1) > CHANGED_LEVELS
                    row = {"suite": suite, "pool": pool, "task_id": task_id, "demo": demo,
                           "traj_id": r["traj_id"], "condition": r["condition"], "multiple": mult,
                           "target_offset_m": r.get("target_offset_m"),
                           "shift_cm": big["cm"], "shift_px": big["px"], "body": big["body"],
                           "px_body_cm": big["px_body_cm"],
                           "mean_abs_diff": float(d.mean()), "changed_frac": float(mask.mean())}
                    if obj:
                        row["obj_shift_cm"], row["obj_shift_px"] = body_shift(
                            s["object_pos"], r["object_pos"], M, obj)
                    if (r["condition"] == "F" and ok75 is not None and mult is not None
                            and mult <= NEAR_MAX_MULT):
                        far = largest_shift(ok75["object_pos"], r["object_pos"], M)
                        row["from_ok75_cm"], row["from_ok75_px"] = far["cm"], far["px"]
                        if obj:
                            row["from_ok75_obj_cm"], row["from_ok75_obj_px"] = body_shift(
                                ok75["object_pos"], r["object_pos"], M, obj)
                    rows.append(row)
                    if r["condition"] == "F" and mult is not None and mult >= 2.5 and obj:
                        for pos in (s["object_pos"][obj], r["object_pos"][obj]):
                            col, q = project(M, pos)
                            size = h.image_size
                            for name, (c2, q2) in {"direct": (col, q),
                                                   "row_flipped": (col, size - 1 - q),
                                                   "mirrored_column_null": (size - 1 - col, q)}.items():
                                w = window_changed(mask, c2, q2)
                                if w is not None:
                                    check[name].append(w)
            print(f"{pool}: {len(rows) - n_before} rollouts", flush=True)
        h.close()
        checks[suite] = {k: float(np.mean(v)) if v else None for k, v in check.items()}
        print(f"{suite}: projection check, share of window changed {checks[suite]}", flush=True)
        cameras[suite] = {str(k): v.tolist() for k, v in cameras[suite].items()}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"changed_levels": CHANGED_LEVELS, "cameras": cameras,
                                    "projection_check": checks, "rows": rows}))
    print(f"{len(rows)} rollouts -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
