#!/usr/bin/env python3
"""Score the evaluation pools with a tuned judge (Amendment 6 §5-7).

The tuned model is evaluated through the identical scoring stack as every
other judge — `HFVLMScorer` by local path, same readout, same mass guard —
so the only difference between the base row and the tuned row is the weights.
Scores are written for the FULL pools; the held-out-task filtering happens in
the analysis, so a mistake there is recoverable without re-scoring.

If a base-model score file this comparison needs is missing for some pool,
it is scored here too, with the same code path.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


from nearmiss.ladder import LadderVariant  # noqa: E402

KEEP_KEYS = ("traj_id", "task_id", "task", "demo", "condition",
             "boundary_multiple", "target_offset_m", "success")
DEFAULTS = {"boundary_multiple": 0.0}

# Evaluation pools (Amendment 6 §2): the training suites (held-out tasks are
# filtered at analysis) and the fully held-out suite.
POOLS = ["libero_spatial", "libero_goal", "libero_10_r2", "libero_object"]


def score_pool(variant: LadderVariant, data: Path, out_path: Path) -> None:
    from nearmiss.scoring import build

    if out_path.exists():
        print(f"[{variant.variant_id}/{data.name}] cached, skipping", flush=True)
        return
    index = json.loads((data / "index.json").read_text())
    scorer = build(variant)
    t0, rows = time.time(), []
    for i, r in enumerate(index):
        frames = np.load(data / f"{r['traj_id']}.npz")["frames"]
        score, raw = scorer.score_episode(frames, r["task"])
        rows.append({**{k: r.get(k, DEFAULTS.get(k)) for k in KEEP_KEYS},
                     "score": float(score)})
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(index)} ({time.time()-t0:.0f}s)", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows))
    print(f"[{variant.variant_id}/{data.name}] {len(rows)} rows in "
          f"{time.time()-t0:.0f}s -> {out_path}", flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--condition", choices=["binary", "calibrated"], required=True)
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--data-root", type=Path, default=Path("data/scripted"))
    p.add_argument("--out", type=Path, default=Path("results/repair"))
    # Rebuttal: several seeds and splits are scored into one directory, so each
    # tuned model's files carry a tag (e.g. submission_s1); the base model is
    # the same for all of them and is scored once (--base-only).
    p.add_argument("--tag", default="")
    p.add_argument("--pools", nargs="+", default=POOLS)
    p.add_argument("--base-only", action="store_true")
    p.add_argument("--no-base", action="store_true")
    args = p.parse_args()

    prompt = "binary" if args.condition == "binary" else "zero_shot"
    base = LadderVariant(variant_id=f"base_{args.condition}", backend="hf_vlm",
                         model="Qwen/Qwen2.5-VL-7B-Instruct", prompt=prompt)
    tag = f"_{args.tag}" if args.tag else ""

    if not args.base_only:
        # With a tag, the checkpoint is train_judge_lora.py's tagged directory;
        # falling back to the untagged one would score the wrong weights under
        # the tag's name.
        default = (f"checkpoints/judge_lora_{args.condition}_{args.tag}/merged" if args.tag
                   else f"checkpoints/judge_lora_{args.condition}/merged")
        model_dir = args.model_dir or Path(default)
        if not (model_dir / "config.json").exists():
            raise SystemExit(f"no merged model at {model_dir}")
        tuned = LadderVariant(variant_id=f"tuned_{args.condition}{tag}", backend="hf_vlm",
                              model=str(model_dir), prompt=prompt)
        for suite in args.pools:
            score_pool(tuned, args.data_root / suite,
                       args.out / f"scores_tuned_{args.condition}{tag}__{suite}.json")
    # Base rows under the SAME prompt, for the paired comparison. Existing
    # sweeps cover most of these, but scoring them here guarantees the base
    # and tuned rows differ in weights alone (same code, same session).
    if not args.no_base:
        for suite in args.pools:
            score_pool(base, args.data_root / suite,
                       args.out / f"scores_base_{args.condition}__{suite}.json")

    print("REPAIR SCORING COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
