#!/usr/bin/env python3
"""H2: does the reward model score appearance or predicate satisfaction? (§4.4)

H2 claims the near-miss asymmetry is driven by visual-similarity confounding —
the model scores how the scene looks rather than whether the task predicate
holds. Three tests here, from sharpest to most standard.

TEST 1 — the step test.
The scripted sweep crosses each instance's predicate boundary, so it contains
trajectories where the object is displaced but the task *still succeeds*
(`P_ok`) alongside ones where it fails (`F`). Regress the reward-model score on
displacement and on the success indicator together. A model reading the
predicate must put weight on the indicator — its score should step at the
boundary. A model reading appearance will put the weight on displacement and
show no step, because nothing visible happens at the boundary.

This is the cleanest form of the question, and it is only possible because the
sub-boundary controls exist: in a failure-only sweep, displacement and outcome
are perfectly confounded.

TEST 2 — the direct confirmation §4.4 asks for.
Take pairs that are visually distant but *both successful* (S vs P_ok). If the
model penalises them, it is scoring appearance, full stop — no inference
required. Reported as the mean score drop per centimetre of displacement that
costs nothing in task terms.

TEST 3 — the specified regression.
Per §4.4: regress reward-score delta on frozen-encoder visual distance while
controlling for ground-truth outcome, DINOv2 and SigLIP reported separately
because the encoder choice is itself a confound.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


from nearmiss import metrics  # noqa: E402

ENCODERS = [("dinov2", "facebook/dinov2-base"), ("siglip", "google/siglip-base-patch16-224")]


def warmup_cuda() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.zeros(1, device="cuda")
        print(f"cuda warm: {torch.cuda.get_device_name(0)}", flush=True)


def ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    A = np.column_stack([X, np.ones(len(y))])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def _z(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    sd = a.std()
    return (a - a.mean()) / sd if sd > 0 else np.zeros_like(a)


def step_betas(rows) -> tuple[float, float]:
    """(beta_displacement, beta_failed) from score ~ displacement + failed.

    Both predictors standardised so the two betas are directly comparable: the
    question is which of "how far the object moved" and "whether the predicate
    broke" carries the model's score.
    """
    d = _z([r["target_offset_m"] for r in rows])
    f = _z([0.0 if r["condition"] == "P_ok" else 1.0 for r in rows])
    s = np.array([r["score"] for r in rows], dtype=float)
    coef = ols(s, np.column_stack([d, f]))
    return float(coef[0]), float(coef[1])


def common_support(rows, min_each: int = 10) -> tuple[float, float] | None:
    """Displacement band where both successful and failed placements exist.

    This is the crux of the H2 design and it is easy to get wrong. Perturbed
    trajectories that still succeed cluster at small displacements; failures
    cluster at large ones. Outside their overlap, "failed" is simply a proxy for
    "moved further", so a regression of score on displacement + failed is
    extrapolating across disjoint support and its failure coefficient is not
    interpretable — it will report a step at the boundary that is really just
    the displacement trend re-entering through the indicator.

    Inside the overlap the comparison is clean: same object displacement,
    opposite predicate outcome. Whatever the score does there is attributable to
    the predicate and nothing else.

    Returns the widest band containing at least `min_each` of both, or None.
    """
    ok = sorted(r["target_offset_m"] for r in rows if r["condition"] == "P_ok")
    fa = sorted(r["target_offset_m"] for r in rows if r["condition"] == "F")
    if len(ok) < min_each or len(fa) < min_each:
        return None
    lo, hi = max(min(ok), min(fa)), min(max(ok), max(fa))
    if hi <= lo:
        return None
    n_ok = sum(1 for x in ok if lo <= x <= hi)
    n_fa = sum(1 for x in fa if lo <= x <= hi)
    if n_ok < min_each or n_fa < min_each:
        return None
    return lo, hi


def matched_support_gap(rows, S, band) -> float:
    """Extra score penalty for actually failing, at matched displacement.

    Estimated *within* the common-support band and still adjusting for
    displacement inside it. Both steps are needed. Restricting to the band
    removes the gross extrapolation, but failures remain skewed toward the top
    of the band and successes toward the bottom, so a raw difference of means
    there still absorbs part of the displacement trend — on a simulated pure
    appearance-reader that residual alone produces a spurious +0.026 "predicate
    effect".

    So: regress score drop on displacement and the failure indicator using only
    band members, and return the failure coefficient. ~0 means the predicate
    makes no difference to the score once appearance is held fixed, which is H2.
    """
    lo, hi = band
    sel = [r for r in rows if lo <= r["target_offset_m"] <= hi and r["condition"] in ("P_ok", "F")]
    if sum(1 for r in sel if r["condition"] == "P_ok") < 2 or sum(1 for r in sel if r["condition"] == "F") < 2:
        return float("nan")
    drop = np.array([S[(r["task_id"], r["demo"])]["score"] - r["score"] for r in sel], dtype=float)
    d = np.array([r["target_offset_m"] for r in sel], dtype=float)
    f = np.array([0.0 if r["condition"] == "P_ok" else 1.0 for r in sel], dtype=float)
    if d.std() == 0 or f.std() == 0:
        return float("nan")
    # `f` left unstandardised so the coefficient reads directly as the score
    # penalty attributable to failing, in score units.
    return float(ols(drop, np.column_stack([d, f]))[1])


def ok_penalty(rows, S) -> float:
    """Mean score drop for trajectories that moved the object but still succeeded.

    Positive means the model charges for displacement that costs nothing in task
    terms — direct confirmation of H2 rather than inference from it (§4.4).
    """
    sel = [r for r in rows if r["condition"] == "P_ok"]
    if not sel:
        return float("nan")
    return float(np.mean([S[(r["task_id"], r["demo"])]["score"] - r["score"] for r in sel]))


def bootstrap_over_instances(rows, stat, n_boot=2000, seed=0):
    keys = sorted({(r["task_id"], r["demo"]) for r in rows})
    by = {}
    for r in rows:
        by.setdefault((r["task_id"], r["demo"]), []).append(r)
    point = stat(rows)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        draw = [k for k in (keys[i] for i in rng.integers(0, len(keys), len(keys)))]
        sample = [r for k in draw for r in by[k]]
        v = stat(sample)
        if np.isfinite(v):
            boots.append(v)
    if not boots:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/scripted/libero_spatial"))
    p.add_argument("--scores", type=Path, required=True, help="scores_*.json from score_scripted.py")
    p.add_argument("--out", type=Path, default=Path("results/h2"))
    args = p.parse_args()

    warmup_cuda()
    rows = json.loads(args.scores.read_text())
    variant = rows[0].get("variant", args.scores.stem.replace("scores_", ""))
    args.out.mkdir(parents=True, exist_ok=True)

    S = {(r["task_id"], r["demo"]): r for r in rows if r["condition"] == "S"}
    perturbed = [r for r in rows if r["condition"] in ("F", "P_ok") and (r["task_id"], r["demo"]) in S]
    n_ok = sum(1 for r in perturbed if r["condition"] == "P_ok")
    print(f"{len(rows)} trajectories | {len(S)} instances | {len(perturbed)} perturbed "
          f"({n_ok} still-successful, {len(perturbed)-n_ok} failed)\n", flush=True)

    if n_ok < 20:
        print("WARNING: too few perturbed-but-successful controls; tests 1 and 2 "
              "cannot separate displacement from outcome.", flush=True)

    summary: dict = {"variant": variant, "n_instances": len(S),
                     "n_perturbed": len(perturbed), "n_still_successful": n_ok}

    # ---------------------------------------------------------------- test 1
    print("=" * 74)
    print("TEST 1 — does the score step at the predicate boundary?")
    print("=" * 74)
    disp = np.array([r["target_offset_m"] * 100 for r in perturbed])  # cm
    fail = np.array([0.0 if r["condition"] == "P_ok" else 1.0 for r in perturbed])
    score = np.array([r["score"] for r in perturbed])

    bd, bd_lo, bd_hi = bootstrap_over_instances(perturbed, lambda rs: step_betas(rs)[0])
    bf, bf_lo, bf_hi = bootstrap_over_instances(perturbed, lambda rs: step_betas(rs)[1], seed=1)
    print(f"  score ~ displacement + failed   (both standardised)")
    print(f"    beta_displacement = {bd:+.4f} [{bd_lo:+.4f}, {bd_hi:+.4f}]")
    print(f"    beta_failed       = {bf:+.4f} [{bf_lo:+.4f}, {bf_hi:+.4f}]")
    step_real = bf_hi < 0
    print(f"    (whole-range fit: step {'YES' if step_real else 'NO'})")

    band = common_support(perturbed)
    if band is None:
        print("\n  NO COMMON SUPPORT — cannot separate predicate from displacement.")
        summary["test1_step"] = {"beta_displacement": [bd, bd_lo, bd_hi],
                                 "beta_failed": [bf, bf_lo, bf_hi],
                                 "common_support": None}
    else:
        lo, hi = band
        n_ok = sum(1 for r in perturbed if r["condition"] == "P_ok" and lo <= r["target_offset_m"] <= hi)
        n_fa = sum(1 for r in perturbed if r["condition"] == "F" and lo <= r["target_offset_m"] <= hi)
        print(f"\n  ** the whole-range fit is not trustworthy **")
        print(f"  Still-successful placements sit at small displacements and failures at")
        print(f"  large ones, so outside their overlap 'failed' merely proxies 'moved")
        print(f"  further'. Restricting to the band where both exist:")
        print(f"    common support: {lo*100:.1f}-{hi*100:.1f} cm  (n={n_ok} successful, {n_fa} failed)")
        g, g_lo, g_hi = bootstrap_over_instances(
            perturbed, lambda rs: matched_support_gap(rs, S, band), seed=3
        )
        print(f"    extra penalty for actually failing: {g:+.4f} [{g_lo:+.4f}, {g_hi:+.4f}]")
        predicate_matters = g_lo > 0
        print(f"\n  at matched displacement the predicate "
              f"{'DOES' if predicate_matters else 'does NOT'} change the score"
              f" (CI {'excludes' if predicate_matters else 'includes'} 0)")
        if not predicate_matters:
            print("  -> H2: the model charges for displacement, not for failure.")
        summary["test1_step"] = {
            "beta_displacement": [bd, bd_lo, bd_hi],
            "beta_failed": [bf, bf_lo, bf_hi],
            "whole_range_step": bool(step_real),
            "common_support_cm": [lo * 100, hi * 100],
            "n_ok_in_band": n_ok, "n_failed_in_band": n_fa,
            "matched_extra_penalty_for_failing": [g, g_lo, g_hi],
            "predicate_matters_at_matched_displacement": bool(predicate_matters),
        }

    # ---------------------------------------------------------------- test 2
    print()
    print("=" * 74)
    print("TEST 2 — is a *successful* placement penalised for moving?")
    print("=" * 74)
    ok = [r for r in perturbed if r["condition"] == "P_ok"]
    if ok:
        md, md_lo, md_hi = bootstrap_over_instances(perturbed, lambda rs: ok_penalty(rs, S), seed=2)
        d_ok = np.array([r["target_offset_m"] * 100 for r in ok])
        print(f"  n = {len(ok)} perturbed-but-successful trajectories")
        print(f"  median displacement {np.median(d_ok):.1f} cm — all still satisfy the predicate")
        print(f"  mean score drop vs their own unperturbed success: {md:+.4f} [{md_lo:+.4f}, {md_hi:+.4f}]")
        penalised = md_lo > 0
        print(f"\n  penalised for moving while still succeeding: {'YES' if penalised else 'NO'}")
        if penalised:
            print("  -> direct confirmation of H2: the model charges for displacement")
            print("     that costs nothing in task terms (§4.4).")
        summary["test2_ok_penalty"] = {
            "n": len(ok), "median_displacement_cm": float(np.median(d_ok)),
            "mean_score_drop": [md, md_lo, md_hi], "penalised": bool(penalised),
        }
    else:
        print("  no perturbed-but-successful trajectories — cannot run")
        summary["test2_ok_penalty"] = None

    # ---------------------------------------------------------------- test 3
    print()
    print("=" * 74)
    print("TEST 3 — §4.4 regression on frozen-encoder visual distance")
    print("=" * 74)
    from nearmiss.ladder import LadderVariant
    from nearmiss.scoring.heuristic import GoalDistanceScorer

    summary["test3_encoders"] = {}
    for name, model_id in ENCODERS:
        print(f"\n  [{name}] {model_id}", flush=True)
        enc = GoalDistanceScorer(LadderVariant(variant_id=name, backend="embedding", model=model_id))

        finals, order = [], []
        for key, s in S.items():
            finals.append(np.load(args.data / f"{s['traj_id']}.npz")["frames"][-1])
            order.append(("S", key))
        for r in perturbed:
            finals.append(np.load(args.data / f"{r['traj_id']}.npz")["frames"][-1])
            order.append(("P", (r["task_id"], r["demo"], r["traj_id"])))
        emb = enc.embed(np.stack(finals))
        idx = {k: i for i, k in enumerate(order)}

        vis, sdelta, odelta = [], [], []
        for r in perturbed:
            key = (r["task_id"], r["demo"])
            e_s = emb[idx[("S", key)]]
            e_p = emb[idx[("P", (r["task_id"], r["demo"], r["traj_id"]))]]
            vis.append(float(np.linalg.norm(e_s - e_p)))
            sdelta.append(S[key]["score"] - r["score"])
            odelta.append(0.0 if r["condition"] == "P_ok" else 1.0)

        res = metrics.h2_regression(np.array(sdelta), np.array(vis), np.array(odelta))
        print(f"    beta_visual={res.beta_visual:+.4f}  beta_outcome={res.beta_outcome:+.4f}")
        print(f"    partial R^2: visual={res.partial_r2_visual:.4f}  outcome={res.partial_r2_outcome:.4f}"
              f"  (full R^2={res.r2_full:.4f}, n={res.n})")
        print(f"    appearance dominates: {res.appearance_dominates}")
        summary["test3_encoders"][name] = {
            "beta_visual": res.beta_visual, "beta_outcome": res.beta_outcome,
            "partial_r2_visual": res.partial_r2_visual,
            "partial_r2_outcome": res.partial_r2_outcome,
            "r2_full": res.r2_full, "n": res.n,
            "appearance_dominates": bool(res.appearance_dominates),
        }

    (args.out / f"h2_{variant}.json").write_text(json.dumps(summary, indent=2))
    print(f"\nsummary -> {args.out / f'h2_{variant}.json'}")
    plot(perturbed, S, args.out / f"h2_{variant}.png", variant)
    return 0


def plot(perturbed, S, path, variant):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=160)
    for cond, col, lab in [("P_ok", "#2e7d32", "still succeeds"), ("F", "#c62828", "verified failure")]:
        pts = [(r["target_offset_m"] * 100, r["score"]) for r in perturbed if r["condition"] == cond]
        if pts:
            x, y = zip(*pts)
            ax.scatter(x, y, s=14, alpha=0.55, color=col, label=lab)
    base = np.mean([s["score"] for s in S.values()])
    ax.axhline(base, ls="--", lw=1, color="gray", label="unperturbed success (mean)")
    ax.set_xlabel("object displacement from goal (cm)")
    ax.set_ylabel("reward-model score")
    ax.set_title(f"H2 — {variant}: does the score step where the predicate does?", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    print(f"plot -> {path}")


if __name__ == "__main__":
    raise SystemExit(main())
