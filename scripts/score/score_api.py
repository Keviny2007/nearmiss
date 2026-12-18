#!/usr/bin/env python3
"""Score scripted pools with hosted API anchors (the lineage gap, §4.3).

Every functional judge in the pool except Pixtral descends from a Qwen
backbone, and the task-vs-judge decomposition is therefore range-restricted on
exactly the axis it measures. A frontier API model is the one class of judge
that is both certainly non-Qwen and likely to pass the functionality screen.

Scope is deliberate: the two headline suites only, two prompts, one model.
The API rungs use generated-text or logprob readouts as resolved by
`APIVLMScorer` per rung — a different measurement class from the local
probability-mass readout, recorded per row and reported as such, never pooled
silently with the local rungs' scores.

Costs: ~8 low-detail frames per episode ≈ 700 image tokens; the two-suite
sweep is ~1,050 episodes x 2 rungs. The scorer's call cap is set from the pool
size plus retry slack, so a runaway loop cannot outspend the estimate by more
than the slack.

Run from a login node or laptop — no GPU. The key comes from OPENAI_API_KEY or
the repo-root .env (git-ignored), and is never printed or written to results.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


from nearmiss.ladder import LadderVariant  # noqa: E402
from nearmiss.scoring import build  # noqa: E402
from nearmiss.scoring.base import TOLERANCE_SENTENCE  # noqa: E402

# The same per-task tolerances the local *_tol rungs state (score_ladder_scripted.py).
TOLERANCE_CM = {k: v for k, v in json.loads(
    (Path(__file__).resolve().parents[2] / "src" / "nearmiss" / "data" / "task_tolerance.json")
    .read_text()).items() if not k.startswith("_")}

KEEP_KEYS = ("traj_id", "task_id", "task", "demo", "condition",
             "boundary_multiple", "target_offset_m", "success")
DEFAULTS = {"boundary_multiple": 0.0}


def tolerance_kwargs(task: str) -> dict:
    """The `tolerance` kwarg a *_tol prompt needs for this task (KeyError if it has none)."""
    return {"tolerance": TOLERANCE_SENTENCE.format(cm=TOLERANCE_CM[task])}


def api_ladder(model: str, tolerance: bool = False) -> list[LadderVariant]:
    """The two API rungs; with `tolerance`, the same rungs with the task's tolerance stated in cm."""
    tag = model.replace(".", "").replace("-", "_")
    # Claude models go through the Anthropic Messages API (scoring/claude.py),
    # Gemini models through the Gemini API (scoring/gemini.py; batch scoring
    # in score_api_batch.py); everything else through the OpenAI-compatible
    # scorer in scoring/vlm.py.
    backend = ("anthropic_vlm" if model.startswith("claude")
               else "gemini_vlm" if model.startswith("gemini") else "api_vlm")
    suffix = "_tol" if tolerance else ""
    return [
        LadderVariant(variant_id=f"{tag}_binary{suffix}", backend=backend, model=model,
                      prompt=f"binary{suffix}", notes="API anchor, non-Qwen lineage"),
        LadderVariant(variant_id=f"{tag}_zs{suffix}", backend=backend, model=model,
                      prompt=f"zero_shot{suffix}", notes="API anchor, non-Qwen lineage"),
    ]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, nargs="+",
                   default=[Path("data/scripted/libero_spatial"),
                            Path("data/scripted/libero_object")])
    p.add_argument("--out", type=Path, default=Path("results/api_anchors"))
    p.add_argument("--model", default="gpt-5.5")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None,
                   help="smoke: first N records per pool")
    p.add_argument("--tolerance", action="store_true",
                   help="score the *_tol prompts, on tasks with a stated tolerance only")
    args = p.parse_args()

    pools = []
    for d in args.data:
        index = json.loads((d / "index.json").read_text())
        if args.tolerance:
            index = [r for r in index if r["task"] in TOLERANCE_CM]
        if args.limit:
            index = index[:args.limit]
        pools.append((d, index))
        print(f"{d}: {len(index)} records", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    n_total = sum(len(ix) for _, ix in pools)

    for rung in api_ladder(args.model, tolerance=args.tolerance):
        for d, index in pools:
            if not index:
                continue
            suite = d.name
            out_path = args.out / f"scores_{rung.variant_id}__{suite}.json"
            if out_path.exists():
                print(f"[{rung.variant_id}/{suite}] cached, skipping", flush=True)
                continue
            scorer = build(rung)
            scorer.max_calls = math.ceil(len(index) * 1.25)  # pool + retry slack

            frames = {r["traj_id"]: np.load(d / f"{r['traj_id']}.npz")["frames"]
                      for r in index}
            print(f"\n=== {rung.variant_id} on {suite} ({len(index)} episodes, "
                  f"cap {scorer.max_calls}) ===", flush=True)

            # The first episode resolves the readout serially, so the whole rung
            # commits to one instrument before any concurrency starts.
            t0 = time.time()
            first = index[0]
            kw = tolerance_kwargs if args.tolerance else (lambda task: {})
            s0, raw0 = scorer.score_episode(frames[first["traj_id"]], first["task"], **kw(first["task"]))

            def one(r):
                score, raw = scorer.score_episode(frames[r["traj_id"]], r["task"], **kw(r["task"]))
                return {**{k: r.get(k, DEFAULTS.get(k)) for k in KEEP_KEYS},
                        "score": score, "readout": raw.get("readout"),
                        "parse_failure": bool(raw.get("parse_failure")),
                        # Kept so parsing can be audited or redone offline.
                        "text": raw.get("text")}

            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                rest = list(ex.map(one, index[1:]))
            rows = [{**{k: first.get(k, DEFAULTS.get(k)) for k in KEEP_KEYS},
                     "score": s0, "readout": raw0.get("readout"),
                     "parse_failure": bool(raw0.get("parse_failure")),
                     "text": raw0.get("text")}] + rest

            n_pf = sum(r["parse_failure"] for r in rows)
            modes = {r["readout"] for r in rows}
            out_path.write_text(json.dumps(rows))
            print(f"  done in {time.time()-t0:.0f}s, {len(rows)} rows, "
                  f"{scorer.calls_made} calls, readouts {sorted(modes)}, "
                  f"{n_pf} parse failures -> {out_path}", flush=True)
            if getattr(scorer, "usage", None):
                print(f"  tokens: {scorer.usage}", flush=True)
            if n_pf / max(1, len(rows)) > 0.05:
                print(f"  WARNING: parse-failure rate {n_pf/len(rows):.1%} — "
                      "report per §4.4; a rung that mostly fails to parse is not "
                      "a rung that scores at chance", flush=True)

    print(f"\nAPI SCORING COMPLETE ({n_total} episodes/rung budgeted)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
