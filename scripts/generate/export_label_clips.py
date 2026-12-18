#!/usr/bin/env python
"""Cut the image sheets for the human labelling study. Run where the rollouts live.

Each sheet holds one instance as the judges saw it: one row per clip, eight frames
across, chosen by the same `sample_frames` the judges use, at the judges' 256 pixels and
lossless, so "the same input" is literal. Part 2 plays video instead; see
render_label_videos.py.

Reads results/human_labels/design.json (written by sample_label_clips.py).
Writes <site>/sheets/<id>.webp and results/human_labels/export_report.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from nearmiss.scoring.base import sample_frames

ROOT = Path(__file__).resolve().parents[2]
SIZE = 256


def pools_for(suite: str) -> list[str]:
    return [f"libero_{suite}", f"libero_{suite}_ext"]


def find_rollout(base: Path, pools: list[str], traj_id: str) -> Path:
    hits = [base / p / f"{traj_id}.npz" for p in pools if (base / p / f"{traj_id}.npz").exists()]
    if len(hits) != 1:
        raise FileNotFoundError(f"{traj_id}: expected one rollout in {pools}, found {len(hits)}")
    return hits[0]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--design", type=Path, default=ROOT / "results" / "human_labels" / "design.json")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "scripted")
    p.add_argument("--site", type=Path, default=ROOT / "data" / "labeling_site")
    p.add_argument("--report", type=Path, default=ROOT / "results" / "human_labels" / "export_report.json")
    p.add_argument("--limit", type=int, default=0, help="only the first N sheets, for a size check")
    args = p.parse_args()

    design = json.loads(args.design.read_text())
    n_frames = design["n_frames"]
    out = args.site / "sheets"
    out.mkdir(parents=True, exist_ok=True)
    indexes: dict = {}
    report = {"frames_sha1": {}, "bytes": 0, "mismatch": []}

    items = sorted(design["sheets"].items())
    if args.limit:
        items = items[: args.limit]
    for sheet, meta in items:
        strips = []
        for traj_id, stored in zip(meta["rows"], meta["stored_success"]):
            f = find_rollout(args.data, pools_for(meta["suite"]), traj_id)
            idx = indexes.setdefault(f.parent, {r["traj_id"]: r for r in json.loads((f.parent / "index.json").read_text())})
            if bool(idx[traj_id]["success"]) != bool(stored):
                report["mismatch"].append({"sheet": sheet, "traj_id": traj_id, "pool": f.parent.name})
            frames = sample_frames(np.load(f)["frames"], n_frames)
            if frames.shape != (n_frames, SIZE, SIZE, 3):
                raise ValueError(f"{f}: frames have shape {frames.shape}")
            report["frames_sha1"][f"{meta['suite']}/{traj_id}"] = hashlib.sha1(frames.tobytes()).hexdigest()
            strips.append(np.concatenate(list(frames), axis=1))
        path = out / f"{sheet}.webp"
        Image.fromarray(np.concatenate(strips, axis=0)).save(path, "WEBP", lossless=True, method=4)
        report["bytes"] += path.stat().st_size

    report["n_sheets"] = len(items)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1))
    print("sheets", len(items), "MB", round(report["bytes"] / 1e6, 1), "rollouts hashed", len(report["frames_sha1"]),
          "stored-label mismatches", len(report["mismatch"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
