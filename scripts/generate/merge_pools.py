#!/usr/bin/env python3
"""Merge generated pools into one directory.

Long suites are generated in parallel halves (one job per task subset) to fit
the time limit; the analysis and training read one directory per suite. Files
are hard-linked, so the halves stay intact and no space is used twice.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--parts", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if (args.out / "index.json").exists():
        raise SystemExit(f"{args.out}/index.json exists — refusing to overwrite")
    # Parts must differ only in which tasks/demos they cover; a part rendered
    # with another camera or push must not be merged in silently.
    per_part = {"task_ids", "out", "demo_offset"}
    settings = [{k: v for k, v in json.loads((p / "generation.json").read_text()).items()
                 if k not in per_part}
                for p in args.parts if (p / "generation.json").exists()]
    if any(s != settings[0] for s in settings[1:]):
        raise SystemExit(f"parts were generated with different settings: {settings}")
    args.out.mkdir(parents=True, exist_ok=True)
    merged, seen = [], set()
    for part in args.parts:
        rows = json.loads((part / "index.json").read_text())
        for r in rows:
            if r["traj_id"] in seen:
                raise SystemExit(f"duplicate traj_id {r['traj_id']} in {part}")
            seen.add(r["traj_id"])
            src, dst = part / f"{r['traj_id']}.npz", args.out / f"{r['traj_id']}.npz"
            if not dst.exists():
                os.link(src, dst)
            elif not os.path.samefile(src, dst):
                raise SystemExit(f"{dst} exists and is not {src}")
        merged += rows
        print(f"{part}: {len(rows)} rows, tasks {sorted({r['task_id'] for r in rows})}")
    gen = [json.loads((p / "generation.json").read_text()) for p in args.parts
           if (p / "generation.json").exists()]
    if gen:
        (args.out / "generation.json").write_text(json.dumps(
            {"merged_from": [str(p) for p in args.parts], "parts": gen}, indent=1))
    (args.out / "index.json").write_text(json.dumps(merged, indent=1))
    print(f"merged {len(merged)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
