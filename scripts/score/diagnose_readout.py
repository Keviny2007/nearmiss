#!/usr/bin/env python3
"""Is the score readout measuring the model, or measuring itself?

The first H1 sweep produced 0.4% of probability mass on the rating tokens and an
argmax of 1 on all 400 clips: the model was not answering with a digit at the
scored position, so the "score" was noise from the tail of the distribution.
Any AUROC computed on that says nothing about the model.

This script compares readout strategies on a handful of clips before any sweep
is run again:

  raw            no answer prefix (what failed)
  prefix         chat template + "Rating: "
  prefix_nospace chat template + "Rating:"
  generate       actually generate and parse the text

For each: the probability mass on the rating tokens, and whether success and
gross-failure clips separate. A readout that cannot separate success from gross
failure is not usable to say anything about near-misses, and the §6 kill
criterion applies to the model only once the instrument is known to work.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch


from nearmiss.data.lerobot import load_episodes, release_index
from nearmiss.scoring.base import PROMPTS, sample_frames

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-VL-7B-Instruct"
DATA = sys.argv[2] if len(sys.argv) > 2 else "data/libero_spatial_image"
N_EP = int(sys.argv[3]) if len(sys.argv) > 3 else 8

from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

print(f"loading {MODEL}")
proc = AutoProcessor.from_pretrained(MODEL, max_pixels=200704)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map="cuda"
).eval()
tok = proc.tokenizer

RATINGS = ["1", "2", "3", "4", "5"]
ids_plain = [tok.encode(r, add_special_tokens=False)[0] for r in RATINGS]
ids_space = [tok.encode(" " + r, add_special_tokens=False)[0] for r in RATINGS]
print("rating ids (plain):", ids_plain)
print("rating ids (space):", ids_space)


def build(frames, task, prompt_key="zero_shot", suffix=""):
    sel = sample_frames(frames, 8)
    images = [Image.fromarray(f) for f in sel]
    content = [{"type": "image"} for _ in images] + [
        {"type": "text", "text": PROMPTS[prompt_key].format(n=len(images), task=task, examples="")}
    ]
    text = proc.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    inputs = proc(text=[text + suffix], images=images, return_tensors="pt")
    return {k: v.to(model.device) for k, v in inputs.items()}


def readout(frames, task, suffix, ids):
    inputs = build(frames, task, suffix=suffix)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1].float()
    full = torch.softmax(logits, dim=-1)
    mass = float(full[ids].sum())
    p = torch.softmax(logits[ids], dim=-1).cpu().numpy()
    return float(np.dot(p, np.arange(1, 6))), mass, int(np.argmax(p)) + 1


def top_tokens(frames, task, suffix, k=6):
    inputs = build(frames, task, suffix=suffix)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1].float()
    p = torch.softmax(logits, dim=-1)
    v, i = torch.topk(p, k)
    return [(tok.decode([int(t)]), round(float(pv), 3)) for pv, t in zip(v, i)]


def generate_parse(frames, task):
    inputs = build(frames, task)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    txt = tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    from nearmiss.scoring.base import parse_rating

    return parse_rating(txt), txt.strip().replace("\n", " ")[:90]


eps = load_episodes(DATA, n_episodes=N_EP)
clips = []
for e in eps:
    rel = release_index(e.actions)
    if rel is None:
        continue
    T = len(e)
    clips.append(("S", e.frames, e.task))
    clips.append(("N", e.frames[:rel], e.task))
    clips.append(("G", e.frames[: max(int(rel - 0.35 * T), 3)], e.task))
print(f"{len(clips)} clips from {len(eps)} episodes\n")

print("=" * 78)
print("what does the model actually put at the scored position?")
print("=" * 78)
for suffix in ["", "Rating: ", "Rating:"]:
    print(f"\nsuffix={suffix!r}")
    print("  top tokens (a success clip):", top_tokens(clips[0][1], clips[0][2], suffix))

print("\n" + "=" * 78)
print("does each readout separate success from gross failure?")
print("=" * 78)

from nearmiss.metrics import auroc

for name, suffix, ids in [
    ("raw", "", ids_plain),
    ("prefix", "Rating: ", ids_plain),
    ("prefix+space_ids", "Rating:", ids_space),
]:
    vals = {"S": [], "N": [], "G": []}
    masses = []
    argmaxes = []
    for cond, frames, task in clips:
        v, m, a = readout(frames, task, suffix, ids)
        vals[cond].append(v)
        masses.append(m)
        argmaxes.append(a)
    print(
        f"\n{name:18s} mass={np.mean(masses):.3f}  "
        f"argmax_spread={len(set(argmaxes))}  "
        f"S={np.mean(vals['S']):.2f} N={np.mean(vals['N']):.2f} G={np.mean(vals['G']):.2f}"
    )
    print(
        f"{'':18s} AUROC S-vs-G={auroc(vals['S'], vals['G']):.3f}   "
        f"S-vs-N={auroc(vals['S'], vals['N']):.3f}"
    )

print("\n" + "=" * 78)
print("generation + parse (ground truth for what the model would say)")
print("=" * 78)
gen = {"S": [], "N": [], "G": []}
for cond, frames, task in clips[:18]:
    r, txt = generate_parse(frames, task)
    gen[cond].append(r if r is not None else np.nan)
    print(f"  {cond}  parsed={r}  {txt!r}")
ok = all(len([x for x in gen[c] if not np.isnan(x)]) > 1 for c in "SG")
if ok:
    print(
        f"\n  generated: S={np.nanmean(gen['S']):.2f} N={np.nanmean(gen['N']):.2f} "
        f"G={np.nanmean(gen['G']):.2f}  AUROC S-vs-G="
        f"{auroc([x for x in gen['S'] if not np.isnan(x)], [x for x in gen['G'] if not np.isnan(x)]):.3f}"
    )
