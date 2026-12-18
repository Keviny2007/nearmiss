#!/usr/bin/env python3
"""Score the scripted trajectory pool with the whole capability ladder (§4.3).

H3's unit of analysis is the reward model, so the sample size is the number of
rungs. §4.3 calls for 15-20 spanning a wide quality range, built by construction
rather than collected — the degraded rungs matter as much as the strong ones,
because the correlation needs spread along the x-axis.

Three groups of rungs:

  `ladder()`        local Qwen2.5-VL at two sizes, varied by prompt, frame budget
                    and deliberate degradation, plus two frozen-encoder floors
  `crop_ladder()`   goal-region windows and goal conditioning — a second
                    dimension, added after the first sweep found near-miss and
                    gross discrimination ranking identically (see nearmiss.crop)
  `anchor_ladder()` released reward models and published methods: RoboReward-8B,
                    TOPReward, Molmo2-8B

The anchors were listed as TODO in §4.3 pending released weights. They are
released now, and they matter more than the constructed rungs, because the claim
under test is about the reward models the field actually uses rather than about
degraded Qwen variants.

Results are cached per (trajectory, rung) so a requeued job re-reads instead of
re-scoring.
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
import time
from pathlib import Path

import numpy as np


from nearmiss.crop import box_from_mask, goal_mask  # noqa: E402
from nearmiss.ladder import (  # noqa: E402
    LadderVariant, anchor_ladder, crop_ladder, frame_budget_control, ladder,
    gemma_ladder, lineage_ladder, lineage_prompt_sweep, tolerance_ladder,
)
from nearmiss.scoring.base import (  # noqa: E402
    GOAL_CONDITIONED, TOLERANCE_PROMPTS, TOLERANCE_SENTENCE, warmup_cuda,
)

TOLERANCE_CM = {k: v for k, v in json.loads(
    (Path(__file__).resolve().parents[2] / "src" / "nearmiss" / "data" / "task_tolerance.json")
    .read_text()).items() if not k.startswith("_")}

KEEP_KEYS = ("traj_id", "task_id", "task", "demo", "condition",
             "boundary_multiple", "target_offset_m", "success")
# Unperturbed successes have no boundary multiple and sit at the goal.
DEFAULTS = {"boundary_multiple": 0.0}


def check_index(index: list[dict]) -> None:
    """Fail loudly, once, if the index cannot support the analysis.

    Worth doing up front because the per-rung `except` below is there to let a
    single unavailable model be skipped — but it will just as happily swallow a
    schema bug seventeen times in a row, which is exactly what happened on the
    first attempt: every rung died on its first record and the sweep reported
    "LADDER COMPLETE" with nothing produced.
    """
    if not index:
        raise SystemExit("empty index")
    conds = {r.get("condition") for r in index}
    missing = {k for k in ("traj_id", "task_id", "demo", "condition", "success",
                           "target_offset_m") if any(k not in r for r in index)}
    if missing:
        raise SystemExit(f"index is missing required keys on some records: {sorted(missing)}")
    if "S" not in conds:
        raise SystemExit(f"index has no unperturbed successes; conditions present: {sorted(conds)}")
    if "F" not in conds:
        raise SystemExit(f"index has no verified failures; conditions present: {sorted(conds)}")
    n_near = sum(1 for r in index
                 if r.get("condition") == "F" and r.get("boundary_multiple", 9) <= 1.35)
    if n_near < 20:
        raise SystemExit(f"only {n_near} near-miss failures — H3's near-miss AUROC would be noise")
    print(f"index ok: {len(index)} records, conditions {sorted(conds)}, {n_near} near-miss failures",
          flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/scripted/libero_spatial"))
    p.add_argument("--out", type=Path, default=Path("results/ladder"))
    p.add_argument("--only", nargs="*", default=None, help="restrict to these variant ids")
    args = p.parse_args()

    warmup_cuda()
    index = json.loads((args.data / "index.json").read_text())
    check_index(index)
    args.out.mkdir(parents=True, exist_ok=True)

    frames = {r["traj_id"]: np.load(args.data / f"{r['traj_id']}.npz")["frames"] for r in index}

    # Goal images: the final frame of a successful episode of the same task from
    # a *different instance*.
    #
    # Excluding by instance, not by traj_id. Excluding only the trajectory's own
    # id looks equivalent but is not: a failure of instance d0 would still be
    # eligible to draw d0's own success — the exact goal configuration for its
    # exact object layout — while d0's success itself is excluded from that and
    # must be compared against some other instance's layout. Successes would
    # then be judged against a mismatched scene and failures sometimes against a
    # matched one, which is a systematic difference between the two conditions
    # being discriminated. It reaches only ~1 failure in 18, and it pushes the
    # measurement in the conservative direction, but it is a confound between
    # exactly the two classes every metric here compares.
    succ_by_task: dict[int, list[tuple[str, tuple]]] = {}
    for r in index:
        if r["condition"] == "S":
            succ_by_task.setdefault(r["task_id"], []).append(
                (r["traj_id"], (r["task_id"], r["demo"]))
            )

    # Goal-region masks, one per instance, computed from that instance's success
    # and its siblings by elimination (nearmiss.crop). Frac-independent, so the
    # expensive part is done once and each crop rung only re-centres a window.
    by_inst: dict[tuple, list[dict]] = {}
    for r in index:
        by_inst.setdefault((r["task_id"], r["demo"]), []).append(r)
    gmasks: dict[tuple, np.ndarray] = {}
    for inst, recs in by_inst.items():
        s = next((x for x in recs if x["condition"] == "S"), None)
        if s is None:
            continue  # no success for this instance; crop rungs skip it below
        sibs = [(frames[x["traj_id"]][0], frames[x["traj_id"]][-1])
                for x in recs if x["traj_id"] != s["traj_id"] and len(frames[x["traj_id"]]) >= 2]
        sf = frames[s["traj_id"]]
        gmasks[inst] = goal_mask((sf[0], sf[-1]), sibs)
    n_cropless = sum(len(v) for k, v in by_inst.items() if k not in gmasks)
    print(f"goal masks: {len(gmasks)}/{len(by_inst)} instances "
          f"({n_cropless} trajectories unavailable to crop rungs)", flush=True)

    from nearmiss.scoring import build

    default = (ladder() + crop_ladder() + anchor_ladder() + frame_budget_control()
               + lineage_ladder() + lineage_prompt_sweep())
    # Rebuttal rungs run only when named in --only, so a default sweep (and the
    # glob-based analyses reading its output directory) is exactly as before.
    opt_in = tolerance_ladder() + gemma_ladder()
    rungs = ([v for v in default if args.only is None or v.variant_id in args.only]
             + [v for v in opt_in if args.only is not None and v.variant_id in args.only])
    for rung in rungs:
        out_path = args.out / f"scores_{rung.variant_id}.json"
        if out_path.exists():
            print(f"[{rung.variant_id}] cached, skipping", flush=True)
            continue
        if rung.prompt in TOLERANCE_PROMPTS and not any(r["task"] in TOLERANCE_CM for r in index):
            print(f"[{rung.variant_id}] no task in this pool has a stated tolerance, skipping",
                  flush=True)
            continue
        print(f"\n=== {rung.variant_id} ({rung.backend}/{rung.model}) ===", flush=True)
        # Model construction is separated from row building on purpose. The
        # narrow `except` below re-raises TypeError and friends because those
        # mean a schema bug in our own loop -- but a third-party model whose
        # custom code disagrees with the installed transformers raises TypeError
        # too, and that is an unavailable model, not our bug. Molmo2 did exactly
        # that and killed the whole sweep instead of being skipped.
        try:
            scorer = build(rung)
            probe = index[0]
        except Exception as e:
            print(f"  RUNG UNAVAILABLE: {type(e).__name__}: {e}", flush=True)
            (args.out / f"FAILED_{rung.variant_id}.txt").write_text(f"{type(e).__name__}: {e}")
            continue
        try:
            t0, rows = time.time(), []
            needs_goal = rung.backend == "embedding" or rung.prompt in GOAL_CONDITIONED
            skipped = 0
            for i, r in enumerate(index):
                kw = {}
                if needs_goal:
                    own = (r["task_id"], r["demo"])
                    pool = [t for t, inst in succ_by_task.get(r["task_id"], []) if inst != own]
                    if not pool:
                        skipped += 1
                        continue
                    # Never this instance's own success, and stable across runs:
                    # Python's str hash is salted per process unless
                    # PYTHONHASHSEED is set, so hash() here would pick a
                    # different goal image on every invocation. The choice among
                    # valid goal images is arbitrary either way, but it should
                    # at least be the *same* arbitrary choice each time.
                    pick = zlib.crc32(r["traj_id"].encode()) % len(pool)
                    kw["goal_image"] = frames[sorted(pool)[pick]][-1]
                if rung.crop_frac is not None:
                    inst = (r["task_id"], r["demo"])
                    if inst not in gmasks:
                        skipped += 1
                        continue
                    # One window per instance, reused for every trajectory of
                    # that instance, so it cannot encode the outcome.
                    kw["crop_box"] = box_from_mask(gmasks[inst], rung.crop_frac)
                if rung.prompt in TOLERANCE_PROMPTS:
                    if r["task"] not in TOLERANCE_CM:
                        skipped += 1
                        continue
                    kw["tolerance"] = TOLERANCE_SENTENCE.format(cm=TOLERANCE_CM[r["task"]])
                score, raw = scorer.score_episode(frames[r["traj_id"]], r["task"], **kw)
                # `boundary_multiple` is absent on unperturbed successes — they
                # have no boundary. Default it to 0.0 rather than requiring the
                # key, which is what made every rung die on the first record.
                rows.append({**{k: r.get(k, DEFAULTS.get(k)) for k in KEEP_KEYS},
                             "score": float(score)})
                if (i + 1) % 200 == 0:
                    print(f"  {i+1}/{len(index)} ({time.time()-t0:.0f}s)", flush=True)
            if not rows:
                raise SystemExit(f"{rung.variant_id} produced no rows ({skipped} skipped) — "
                                 "a rung that scores nothing must not be written as an empty file")
            out_path.write_text(json.dumps(rows))
            print(f"  done in {time.time()-t0:.0f}s, {len(rows)} rows"
                  f"{f', {skipped} skipped' if skipped else ''} -> {out_path}", flush=True)
        except (KeyError, TypeError, AttributeError, NameError, IndexError):
            # A programming error, not an unavailable model. Let it kill the run
            # instead of repeating silently for every remaining rung.
            raise
        except Exception as e:  # a rung that genuinely cannot be served
            print(f"  RUNG FAILED: {type(e).__name__}: {e}", flush=True)
            (args.out / f"FAILED_{rung.variant_id}.txt").write_text(f"{type(e).__name__}: {e}")

    print("\nLADDER COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
