#!/usr/bin/env python3
"""Load one judge and score one synthetic clip. Nothing else.

A full sweep is a bad way to find out whether a model loads. The Molmo2 rungs
died twice inside a batch job -- once on a missing trust_remote_code flag, once
on a processor written against transformers 4.x -- and each attempt cost a queue
wait plus the sweep's startup before failing on the first clip.

This is the cheap check to run first when adding a judge: does it construct, does
the readout land on the answer tokens, and which label-token form does it use.

    python scripts/score/probe_model.py --model allenai/Molmo2-8B --prompt binary
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


from nearmiss.ladder import LadderVariant  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--prompt", default="binary")
    p.add_argument("--n-frames", type=int, default=8)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--describe", action="store_true",
                   help="generate a free-text description instead of scoring")
    args = p.parse_args()

    from nearmiss.scoring import build

    v = LadderVariant(variant_id="probe", backend="hf_vlm",
                      model=args.model, prompt=args.prompt, n_frames=args.n_frames)
    print(f"probing {args.model} with prompt={args.prompt!r}", flush=True)
    scorer = build(v)

    # Structured rather than pure noise: a frame sequence with a moving bright
    # patch, so a degenerate processor that collapses the images is more likely
    # to show up as a constant score than it would on random pixels.
    rng = np.random.default_rng(0)
    bg = rng.integers(0, 90, (args.size, args.size, 3)).astype(np.uint8)
    frames = []
    for i in range(args.n_frames):
        f = bg.copy()
        y = 10 + i * (args.size - 30) // max(args.n_frames - 1, 1)
        f[y:y + 16, 20:36] = 255
        frames.append(f)
    frames = np.stack(frames)

    if args.describe:
        # The diagnostic that separates "cannot judge" from "cannot see". A judge
        # scoring at chance with a valid readout and varied outputs is ambiguous:
        # it might lack the capability, or our image plumbing might be wrong for
        # its architecture -- multi-image handling differs a lot between model
        # families, and a LLaVA-style model fed eight frames could be receiving
        # something quite different from what we intend. If it describes the
        # scene correctly, perception works and the problem is the prompt.
        scorer._load()
        import torch
        prompt = (f"You are shown {len(frames)} frames from a video. "
                  "Describe what you see in them, and say how many images you were given.")
        inputs = scorer._build_inputs(frames, prompt)
        with torch.no_grad():
            out = scorer._model.generate(**inputs, max_new_tokens=120, do_sample=False)
        text = scorer._processor.tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"DESCRIBE ({len(frames)} frames, {args.size}px, bright patch moving "
              f"top-to-bottom):\n  {text.strip()[:600]}")
        return 0

    score, raw = scorer.score_episode(frames, "pick up the black bowl and place it on the plate")
    mass = raw.get("rating_token_mass") if isinstance(raw, dict) else None
    form = raw.get("label_form") if isinstance(raw, dict) else None
    print(f"PROBE OK  score={score:.4f}  answer_token_mass={mass}  label_form={form}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
