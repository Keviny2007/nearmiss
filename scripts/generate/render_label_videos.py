#!/usr/bin/env python3
"""Render whole episodes as video for part 2 of the human labelling study.

Generation saved 16 frames per rollout, so a real video needs a fresh replay. The
commands are rebuilt the way generation built them, from the push magnitude in the
pool's index. Replays aren't bit-identical, so a replay can end differently from the
rollout the judges scored. Each clip is therefore replayed until one attempt carries
the clip's label both at the last step and after the idle tail, and ends within 1 mm of
the stored rollout where the task has an offset. If none does after --attempts, the
closest is kept and the report says so. Each report line gives the kept replay's own
labels (any-step, final-state, settled) and its final object offset beside the stored
rollout's. Those labels describe exactly what a rater watches.

Writes <site>/videos/<clip>.mp4 and appends one line per clip to --report. A rerun
skips clips already in the report.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from nearmiss.envs.base import force_egl  # noqa: E402

force_egl()

from nearmiss.boundary import PERTURB_SPECS, ActionRollout  # noqa: E402
from nearmiss.envs.libero import LiberoHarness, ensure_libero_config  # noqa: E402
from nearmiss.envs.targets import obj_of_interest, target_offset  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FPS = 20  # LIBERO's control rate, so playback at 1x is real time
SIZE = 512
SETTLE_STEPS = 25
SAME_ROLLOUT_M = 0.001


def ffmpeg_command(path: Path, size: int = SIZE, fps: int = FPS, crf: int = 20) -> list[str]:
    """H.264 plays in every major browser. A keyframe every second keeps scrubbing responsive; no metadata.

    About 0.5 MB per episode, which keeps all of part 2 inside the artifact host's 256 MB.
    """
    return ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{size}x{size}", "-r", str(fps), "-i", "-", "-an", "-map_metadata", "-1",
            "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-g", str(fps),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]


def write_video(frames: np.ndarray, path: Path) -> int:
    subprocess.run(ffmpeg_command(path, frames.shape[1]), input=frames.tobytes(), check=True)
    return path.stat().st_size


def assess(result, offset, stored_offset, band: str) -> tuple[bool, bool]:
    """(does this replay carry the clip's label on both readings, did it end where the stored rollout did)."""
    expected = band in ("S", "P_ok")
    label_ok = bool(result.success_final) == expected and bool(result.success_settled) == expected
    same = offset is None or stored_offset is None or abs(offset - stored_offset) < SAME_ROLLOUT_M
    return label_ok, same


def best_attempt(replay_once, band: str, stored_offset, attempts: int) -> tuple:
    """Replay until an attempt has the right label and the same ending; else keep the closest.

    `replay_once` returns (RolloutResult, final offset). Returns (result, offset, label_ok, same, tries).
    """
    best, best_rank = None, None
    tries = 0
    for tries in range(1, attempts + 1):
        result, offset = replay_once()
        label_ok, same = assess(result, offset, stored_offset, band)
        gap = abs(offset - stored_offset) if offset is not None and stored_offset is not None else 0.0
        rank = (label_ok, same, -gap)
        if best_rank is None or rank > best_rank:
            best, best_rank = (result, offset, label_ok, same), rank
        if label_ok and same:
            break
    return (*best, tries)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="LIBERO")
    p.add_argument("--suite", required=True, help="e.g. libero_spatial")
    p.add_argument("--datasets", required=True)
    p.add_argument("--design", type=Path, default=ROOT / "results" / "human_labels" / "design.json")
    p.add_argument("--clips", type=Path, default=None, help="JSON list of clip ids; default every better-view clip")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "scripted")
    p.add_argument("--site", type=Path, default=ROOT / "data" / "labeling_site")
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--max-minutes", type=float, default=110.0)
    p.add_argument("--attempts", type=int, default=6)
    args = p.parse_args()

    design = json.loads(args.design.read_text())
    short = args.suite.removeprefix("libero_")
    wanted = set(json.loads(args.clips.read_text())) if args.clips else None
    clips = {c: v for c, v in design["clips"].items()
             if v["suite"] == short and v["view"] == "best" and (wanted is None or c in wanted)}
    # The pool the judges scored: these videos replay the same rollouts at a better resolution.
    index = {r["traj_id"]: r for pool in (args.suite, f"{args.suite}_ext")
             for r in json.loads((args.data / pool / "index.json").read_text())}

    out_dir = args.site / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.report.exists():
        done = {r["clip"] for r in map(json.loads, args.report.open())}

    by_instance = defaultdict(list)
    for c, v in clips.items():
        if c not in done:
            by_instance[(v["task_id"], v["demo"])].append(c)

    ensure_libero_config(args.repo)
    h = LiberoHarness(suite=args.suite, image_size=SIZE, camera="agentview")
    spec = PERTURB_SPECS["terminal_offset"]
    t0 = time.time()
    with args.report.open("a") as report:
        for task_id in sorted({k[0] for k in by_instance}):
            pair = obj_of_interest(h.bddl_path(task_id))
            demos = {d.demo_id: d for d in h.load_demos(task_id, args.datasets, n=1000)}
            for key in sorted(k for k in by_instance if k[0] == task_id):
                if (time.time() - t0) / 60 > args.max_minutes:
                    print("time budget reached; rerun to resume", flush=True)
                    h.close()
                    return 0
                d = demos[key[1]]
                base = h.replay(task_id, d.init_state, d.actions, render=False)
                for c in by_instance[key]:
                    v = clips[c]
                    row = index[v["traj_id"]]
                    actions = (d.actions if row["condition"] == "S" else
                               spec["apply"](ActionRollout(d.actions, base.ee_path), float(row["magnitude"])))

                    def replay_once():
                        r = h.replay(task_id, d.init_state, actions, render=True, settle_steps=SETTLE_STEPS)
                        return r, target_offset(r.object_pos, pair)

                    r, offset, label_ok, same, tries = best_attempt(
                        replay_once, v["band"], row.get("target_offset_m"), args.attempts)
                    size = write_video(r.frames, out_dir / f"{c}.mp4")
                    report.write(json.dumps({
                        "clip": c, "traj_id": v["traj_id"], "suite": short, "task_id": task_id, "demo": key[1],
                        "band": v["band"], "any_step": bool(r.success), "final": bool(r.success_final),
                        "settled": r.success_settled, "n_steps": r.n_steps, "bytes": size,
                        "offset_m": offset, "stored_offset_m": row.get("target_offset_m"),
                        "label_ok": label_ok, "same_rollout": same, "tries": tries}) + "\n")
                    report.flush()
                print(f"t{task_id} {key[1]}: {len(by_instance[key])} clips, {time.time() - t0:.0f}s", flush=True)
    h.close()
    print("RENDER_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
