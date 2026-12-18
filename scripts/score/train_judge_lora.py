#!/usr/bin/env python3
"""Fine-tune the judge on the construction's labels (Amendment 6).

Standard LoRA supervised fine-tuning — deliberately so; the technique is
RoboReward's own augmentation idea and no methodological claim is made. What
is not standard is the data: every label is simulator-verified, and the
calibrated condition's target is each trajectory's position relative to its
instance's own bisected predicate boundary, a label only this construction
can produce.

Everything decision-shaped is fixed in PREREGISTRATION.md Amendment 6 and
mirrored here as defaults: the task-level split, the two label conditions,
the hyperparameters (stated to prevent search, not believed optimal), and the
rule that the final checkpoint is the checkpoint — no selection against
held-out anything.

Trains an answer-token-supervised objective: the loss is masked to the
assistant's reply ("Answer: Yes" / "Rating: 3"), matching the readout the
judge is evaluated with. After training the adapter is merged and saved as a
standalone model directory so the unmodified scoring stack can evaluate it by
path.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np


from nearmiss.config import REPAIR_SPLITS, TRAIN_TASKS  # noqa: E402  (Amendment 6 §2 split)
from nearmiss.scoring.base import PROMPTS, sample_frames  # noqa: E402

BASE = "Qwen/Qwen2.5-VL-7B-Instruct"

N_FRAMES = 8
SEED = 0


def calibrated_target(rec: dict) -> str:
    """Amendment 6 §3's monotone map onto the graded scale."""
    if rec["condition"] == "S":
        return "5"
    if rec["condition"] == "P_ok":
        return "4"
    m = rec.get("boundary_multiple") or 9.0
    if m <= 1.35:
        return "3"
    if m < 2.5:
        return "2"
    return "1"


def build_samples(data_root: Path, condition: str, train_tasks=TRAIN_TASKS,
                  extra_dirs=None) -> list[dict]:
    samples = []
    for suite, tasks in train_tasks.items():
        kept = []
        for d in [suite] + (extra_dirs or {}).get(suite, []):
            index = json.loads((data_root / d / "index.json").read_text())
            kept += [{**r, "_dir": d} for r in index if r["task_id"] in tasks]
        for r in kept:
            if condition == "binary":
                prompt = PROMPTS["binary"].format(n=N_FRAMES, task=r["task"])
                reply = f"Answer: {'Yes' if r['success'] else 'No'}"
            else:
                prompt = PROMPTS["zero_shot"].format(n=N_FRAMES, task=r["task"])
                reply = f"Rating: {calibrated_target(r)}"
            samples.append({"suite": suite, "dir": r["_dir"], "traj_id": r["traj_id"],
                            "prompt": prompt, "reply": reply})
        print(f"  {suite}: {len(kept)} samples from tasks {sorted(tasks)}", flush=True)
    return samples


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--condition", choices=["binary", "calibrated"], required=True)
    p.add_argument("--data-root", type=Path, default=Path("data/scripted"))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--max-pixels", type=int, default=200704)  # matches the scorer
    # Rebuttal: the submission trained one seed on one split. --seed repeats it
    # with other seeds; --split selects REPAIR_SPLITS["goal_transfer"], which
    # holds out a different suite. Defaults reproduce the submission's run.
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--split", choices=sorted(REPAIR_SPLITS), default="submission")
    args = p.parse_args()
    split = REPAIR_SPLITS[args.split]
    out = args.out or Path(f"checkpoints/judge_lora_{args.condition}_{args.split}_s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    samples = build_samples(args.data_root, args.condition, split["train"], split["extra_dirs"])
    print(f"total {len(samples)} training samples ({args.condition})", flush=True)

    processor = AutoProcessor.from_pretrained(BASE, max_pixels=args.max_pixels)
    # `dtype` (transformers >= 4.56; `torch_dtype` is the deprecated name the
    # submission's run used). Same bfloat16 weights either way.
    model = AutoModelForImageTextToText.from_pretrained(
        BASE, dtype=torch.bfloat16, device_map="cuda")
    lora = LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.train()

    opt = torch.optim.AdamW((q for q in model.parameters() if q.requires_grad), lr=args.lr)

    def encode(s: dict):
        frames = np.load(args.data_root / s["dir"] / f"{s['traj_id']}.npz")["frames"]
        imgs = [f for f in sample_frames(frames, N_FRAMES)]
        messages = [
            {"role": "user", "content": (
                [{"type": "image", "image": f} for f in imgs]
                + [{"type": "text", "text": s["prompt"]}])},
            {"role": "assistant", "content": [{"type": "text", "text": s["reply"]}]},
        ]
        text_full = processor.apply_chat_template(messages, tokenize=False)
        text_prompt = processor.apply_chat_template(messages[:1], tokenize=False,
                                                    add_generation_prompt=True)
        from PIL import Image

        pil = [Image.fromarray(f) for f in imgs]
        full = processor(text=[text_full], images=pil, return_tensors="pt")
        prompt_only = processor(text=[text_prompt], images=pil, return_tensors="pt")
        labels = full["input_ids"].clone()
        # Loss only on the assistant span (the answer), Amendment 6 §1.
        labels[:, : prompt_only["input_ids"].shape[1]] = -100
        full["labels"] = labels
        return {k: v.to("cuda") for k, v in full.items()}

    order = list(range(len(samples)))
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        random.shuffle(order)
        for i, idx in enumerate(order):
            batch = encode(samples[idx])
            loss = model(**batch).loss / args.accum
            loss.backward()
            if (i + 1) % args.accum == 0:
                opt.step()
                opt.zero_grad()
                step += 1
                if step % 20 == 0:
                    print(f"epoch {epoch} step {step} loss {loss.item()*args.accum:.4f} "
                          f"({time.time()-t0:.0f}s)", flush=True)
        opt.step()
        opt.zero_grad()

    print(f"training done in {time.time()-t0:.0f}s; merging and saving", flush=True)
    model = model.merge_and_unload()
    merged = out / "merged"
    model.save_pretrained(merged)
    processor.save_pretrained(merged)
    (out / "train_manifest.json").write_text(json.dumps({
        "condition": args.condition, "n_samples": len(samples), "split": args.split,
        "train_tasks": {k: sorted(v) for k, v in split["train"].items()},
        "data_dirs": sorted({s["dir"] for s in samples}),
        "epochs": args.epochs, "lr": args.lr, "rank": args.rank, "seed": args.seed,
    }, indent=1))
    print(f"merged model -> {merged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
