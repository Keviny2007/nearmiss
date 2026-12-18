#!/usr/bin/env python3
"""H3: does near-miss discrimination predict downstream gain? (§4.5)

The unit of analysis is the reward model, so each ladder rung is one point. For
every rung this computes three numbers:

  near_auroc     success vs failures at 1.0-1.35x the predicate boundary
  overall_acc    success vs *all* failures — the metric the field reports
  bon_gain       best-of-N selection gain over random selection

then tests the double dissociation: near-miss discrimination must predict gain
AND overall accuracy must fail to. If both predict there is no contribution,
because RoboReward already published that reward accuracy correlates with RL
performance. The claim lives entirely in the contrast, so the contrast —
rho_near minus rho_overall — is the primary statistic, with its own CI
(PREREGISTRATION.md §4).

The downstream task is selection over a fixed pool of verified trajectories:
draw N of an instance's trajectories, let the rung pick the argmax, record
whether the pick actually succeeded. Conservative in the same sense as §4.5's
BoN-vs-RL argument — the pool does not adapt to the reward model's errors, so a
moving policy would fare no better.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


from nearmiss import metrics  # noqa: E402
from nearmiss.config import NEAR_MAX_MULT  # noqa: E402

PREDICT_MIN = 0.5   # preregistered
FLAT_MAX = 0.3      # preregistered
BON_N = 4           # preregistered
BON_DRAWS = 2000
DECORRELATION_MAX = 0.8
"""Preregistered gate (amendment 1). Round 1's ladder had rho(near, gross) =
+0.936 — every rung a global degradation of one model — so the contrast could
not be estimated and the "both predict" verdict was uninterpretable rather than
negative. Above this threshold the sweep is reported as a failed ladder
construction, not as evidence about H3."""

# Rungs given privileged information about where the task happens: a goal image,
# a goal-region window, or both. Reported separately because they are a
# different *class* of reward model rather than better or worse versions of the
# unaided ones (amendment 1, point 4).
GOAL_CONDITIONED_RUNGS = ("dinov2", "siglip", "goal_")


def best_of_n_gain(rows, n: int = BON_N, draws: int = BON_DRAWS, seed: int = 0) -> float:
    """Success rate when the rung picks the argmax of N candidates, minus random.

    Random selection over the same draws is the baseline, so the gain isolates
    the reward model's contribution rather than the pool's composition. Ties are
    broken randomly to avoid rewarding a degenerate rung that returns a constant
    score — without that, a scorer with no signal at all would appear to pick
    "first", which the pool ordering could make spuriously good or bad.
    """
    by_inst: dict[tuple, list] = {}
    for r in rows:
        by_inst.setdefault((r["task_id"], r["demo"]), []).append(r)
    pools = [v for v in by_inst.values() if len(v) >= n and any(x["success"] for x in v)]
    if not pools:
        return float("nan")

    rng = np.random.default_rng(seed)
    picked = base = 0
    for _ in range(draws):
        pool = pools[rng.integers(0, len(pools))]
        idx = rng.choice(len(pool), size=n, replace=False)
        cand = [pool[i] for i in idx]
        scores = np.array([c["score"] for c in cand], dtype=float)
        best = np.flatnonzero(scores == scores.max())
        picked += bool(cand[best[rng.integers(0, len(best))]]["success"])
        base += bool(cand[rng.integers(0, n)]["success"])
    return (picked - base) / draws


def bon_null(rows, n_sim: int = 200, seed: int = 0) -> tuple[float, float]:
    """(sd, 95th percentile of |gain|) for a scorer with no signal at all.

    A signal-free rung does not score exactly zero gain: it imposes an arbitrary
    but *fixed* ranking, which may happen to favour successes or failures. Each
    such rung is one draw from a distribution centred on zero but not narrow, so
    an observed gain has to be read against this floor rather than against zero.
    Measured here rather than assumed, because it sets what counts as a real
    downstream effect.
    """
    rng = np.random.default_rng(seed)
    gains = []
    for k in range(n_sim):
        shuffled = [{**r, "score": float(rng.random())} for r in rows]
        gains.append(best_of_n_gain(shuffled, seed=int(rng.integers(1 << 30))))
    g = np.array([x for x in gains if np.isfinite(x)])
    return float(g.std()), float(np.percentile(np.abs(g), 95))


def rung_metrics(rows) -> dict:
    S = {(r["task_id"], r["demo"]): r for r in rows if r["condition"] == "S"}
    F = [r for r in rows if r["condition"] == "F" and (r["task_id"], r["demo"]) in S]
    near = [r for r in F if r.get("boundary_multiple", 9) <= NEAR_MAX_MULT]

    def pool(fs):
        return (np.array([S[(r["task_id"], r["demo"])]["score"] for r in fs]),
                np.array([r["score"] for r in fs]))

    gross = [r for r in F if r.get("boundary_multiple", 0) >= 2.5]

    s_n, f_n = pool(near)
    s_a, f_a = pool(F)
    s_g, f_g = pool(gross)
    return {
        "near_auroc": metrics.auroc(s_n, f_n) if len(f_n) else float("nan"),
        # Preregistered competitor: accuracy over the whole failure pool. Note
        # this pool *contains* the near-miss band, so it is mechanically
        # correlated with near_auroc — a limitation of scoring one pool for both
        # metrics, and a reason a positive correlation on both is weaker
        # evidence here than it would be on independent pools.
        "overall_acc": metrics.auroc(s_a, f_a) if len(f_a) else float("nan"),
        # Secondary, exploratory: accuracy on gross failures alone. This is the
        # quantity §1's argument is actually about — the number the field
        # reports, measured in the easy regime that barely occurs during
        # post-training. It shares no trajectories with near_auroc.
        "gross_auroc": metrics.auroc(s_g, f_g) if len(f_g) else float("nan"),
        "bon_gain": best_of_n_gain(rows),
        "n_near": len(near), "n_gross": len(gross), "n_fail": len(F), "n_inst": len(S),
        "score_sd": float(np.std([r["score"] for r in rows])),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=Path("results/ladder"))
    p.add_argument("--out", type=Path, default=Path("results/h3"))
    args = p.parse_args()

    files = sorted(args.dir.glob("scores_*.json"))
    if not files:
        raise SystemExit(f"no scores_*.json in {args.dir}")

    per = {}
    for f in files:
        vid = f.stem.replace("scores_", "")
        m = rung_metrics(json.loads(f.read_text()))
        per[vid] = m

    # §5 exclusion: a rung whose scores are constant carries no information and
    # its AUROC is 0.5 by construction; report it as attempted, exclude from the
    # correlation.
    dead = [v for v, m in per.items() if m["score_sd"] < 1e-6 or not np.isfinite(m["near_auroc"])]
    live = {v: m for v, m in per.items() if v not in dead}

    print(f"{'rung':<16}{'near':>8}{'gross':>8}{'overall':>9}{'BoN gain':>10}{'score sd':>10}")
    print("-" * 61)
    for v, m in sorted(per.items(), key=lambda kv: -kv[1]["near_auroc"]):
        flag = "  (excluded: constant)" if v in dead else ""
        print(f"{v:<16}{m['near_auroc']:>8.3f}{m['gross_auroc']:>8.3f}{m['overall_acc']:>9.3f}"
              f"{m['bon_gain']:>10.4f}{m['score_sd']:>10.4f}{flag}")

    if dead:
        print(f"\nexcluded {len(dead)} constant-score rung(s): {', '.join(dead)}")

    # Noise floor: what a rung with no signal scores on this pool.
    sd_null, p95_null = bon_null(json.loads(files[0].read_text()))
    print(f"\nBoN noise floor (signal-free scorer on this pool): sd {sd_null:.4f}, "
          f"95th pct |gain| {p95_null:.4f}")
    real = [v for v, m in live.items() if abs(m["bon_gain"]) > p95_null]
    print(f"  rungs whose |gain| clears that floor: {len(real)}/{len(live)}")
    if len(live) < 10:
        print(f"\nWARNING: only {len(live)} usable rungs — the H3 correlation is thin.")

    gain = np.array([m["bon_gain"] for m in live.values()])
    near = np.array([m["near_auroc"] for m in live.values()])
    over = np.array([m["overall_acc"] for m in live.values()])
    gross = np.array([m["gross_auroc"] for m in live.values()])

    # --- Decorrelation gate (PREREGISTRATION amendment 1, point 3) ----------
    # Round 1 returned "both predict" from a ladder whose near-miss and
    # gross-failure AUROC ranked identically (rho = 0.936). With predictors that
    # collinear the contrast has nothing to estimate, so the result said nothing
    # about H3 either way. This gate decides, before the verdict is read,
    # whether the ladder is capable of answering the question at all.
    rho_ng = metrics.spearman(near, gross)
    r2_indep = 1.0 - rho_ng ** 2
    gate_open = abs(rho_ng) < DECORRELATION_MAX
    print()
    print("=" * 66)
    print("Ladder decorrelation gate (preregistered: |rho(near, gross)| < "
          f"{DECORRELATION_MAX})")
    print("=" * 66)
    print(f"  rho(near_auroc, gross_auroc)  {rho_ng:+.3f}   (round 1: +0.936)")
    print(f"  near-miss variance independent of gross: {r2_indep:.0%}   (round 1: 10%)")
    gate = ("OPEN — the contrast below is a test of H3" if gate_open else
            "CLOSED — this is a second failed attempt to build a "
            "discriminating ladder, NOT evidence about H3")
    print(f"  GATE: {gate}")

    res = metrics.double_dissociation(gain, near, over, n_boot=4000)
    print()
    print("=" * 66)
    print("H3 — double dissociation")
    print("=" * 66)
    print(f"  n rungs                       {res.n_variants}")
    print(f"  rho(gain, near-miss AUROC)    {res.rho_near_miss:+.3f}  CI {fmt(res.ci_near_miss)}")
    print(f"  rho(gain, overall accuracy)   {res.rho_overall:+.3f}  CI {fmt(res.ci_overall)}")

    # Primary statistic (preregistered): the contrast, with its own CI.
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(4000):
        i = rng.integers(0, len(gain), len(gain))
        d = metrics.spearman(gain[i], near[i]) - metrics.spearman(gain[i], over[i])
        if np.isfinite(d):
            diffs.append(d)
    dlo, dhi = np.percentile(diffs, [2.5, 97.5])
    dpt = res.rho_near_miss - res.rho_overall
    print(f"  CONTRAST rho_near - rho_over  {dpt:+.3f}  CI [{dlo:+.3f}, {dhi:+.3f}]")

    # Secondary contrast against gross-only accuracy. Labelled exploratory: the
    # preregistered competitor is overall accuracy, but that pool contains the
    # near band and is correlated with near_auroc by construction, so the
    # gross-only comparison is the cleaner test of §1's actual claim.
    rho_g = metrics.spearman(gain, gross)
    dg = []
    for _ in range(4000):
        i = rng.integers(0, len(gain), len(gain))
        d = metrics.spearman(gain[i], near[i]) - metrics.spearman(gain[i], gross[i])
        if np.isfinite(d):
            dg.append(d)
    glo, ghi = np.percentile(dg, [2.5, 97.5])
    print(f"  [exploratory] rho(gain, gross-only)  {rho_g:+.3f}")
    print(f"  [exploratory] CONTRAST vs gross-only {res.rho_near_miss - rho_g:+.3f} "
          f"CI [{glo:+.3f}, {ghi:+.3f}]")
    # --- Unaided rungs alone (amendment 1, point 4) -------------------------
    # A crop or a reference image tells the scorer where the task happens. If the
    # correlation only exists among rungs holding that information, the finding
    # is about goal-conditioned reward models, not reward models.
    def is_gc(v):
        return any(t in v for t in GOAL_CONDITIONED_RUNGS)

    unaided = {v: m for v, m in live.items() if not is_gc(v)}
    if len(unaided) >= 8:
        ug = np.array([m["bon_gain"] for m in unaided.values()])
        un = np.array([m["near_auroc"] for m in unaided.values()])
        uo = np.array([m["overall_acc"] for m in unaided.values()])
        print()
        print(f"  unaided rungs only (n={len(unaided)}): rho(gain,near) "
              f"{metrics.spearman(ug, un):+.3f}, rho(gain,overall) "
              f"{metrics.spearman(ug, uo):+.3f}, "
              f"contrast {metrics.spearman(ug, un) - metrics.spearman(ug, uo):+.3f}")
        print(f"  rho(near,gross) among unaided: "
              f"{metrics.spearman(un, np.array([m['gross_auroc'] for m in unaided.values()])):+.3f}")
    else:
        print(f"\n  too few unaided rungs ({len(unaided)}) for a separate correlation")

    print()
    if not gate_open:
        print(f"  verdict: LADDER STILL COLLINEAR (rho={rho_ng:+.3f}) — no H3 verdict is "
              "read from this sweep")
    else:
        print(f"  verdict: {res.verdict(PREDICT_MIN, FLAT_MAX)}")
    print(f"  contrast excludes zero: {'YES' if dlo > 0 else 'NO'}")
    print()
    print(f"  power note: with {res.n_variants} rungs, a predictor with zero signal")
    print(f"  exceeds |rho|={FLAT_MAX} about {metrics.flat_arm_power(res.n_variants, FLAT_MAX, n_sim=4000):.0%} "
          f"of the time.")

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "per_rung": per, "excluded": dead,
        "n_rungs": int(res.n_variants),
        "rho_near": res.rho_near_miss, "ci_near": list(res.ci_near_miss or []),
        "rho_overall": res.rho_overall, "ci_overall": list(res.ci_overall or []),
        "contrast": dpt, "contrast_ci": [float(dlo), float(dhi)],
        "rho_gross_exploratory": float(rho_g),
        "contrast_vs_gross_exploratory": float(res.rho_near_miss - rho_g),
        "contrast_vs_gross_ci": [float(glo), float(ghi)],
        # The gate decides whether `verdict` is about H3 at all. Recorded here so
        # a reader of the JSON cannot take the verdict without it.
        "rho_near_gross": float(rho_ng),
        "near_variance_independent_of_gross": float(r2_indep),
        "decorrelation_max": DECORRELATION_MAX,
        "decorrelation_gate_open": bool(gate_open),
        "verdict": (res.verdict(PREDICT_MIN, FLAT_MAX) if gate_open
                    else f"ladder still collinear (rho={rho_ng:+.3f}) — no H3 verdict"),
        "n_unaided_rungs": len(unaided),
        "predict_min": PREDICT_MIN, "flat_max": FLAT_MAX, "bon_n": BON_N,
        "bon_null_sd": sd_null, "bon_null_p95": p95_null,
        "n_rungs_clearing_noise_floor": len(real),
    }
    (args.out / "h3_summary.json").write_text(json.dumps(summary, indent=2))
    plot(live, args.out / "h3_dissociation.png", res, dpt, (dlo, dhi))
    return 0


def fmt(ci):
    return "n/a" if not ci else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def plot(live, path, res, contrast, cci):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    gain = np.array([m["bon_gain"] for m in live.values()])
    near = np.array([m["near_auroc"] for m in live.values()])
    over = np.array([m["overall_acc"] for m in live.values()])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160, sharey=True)
    for ax, x, lab, rho, col in [
        (axes[0], near, "near-miss AUROC", res.rho_near_miss, "#1f4e79"),
        (axes[1], over, "overall ranking accuracy", res.rho_overall, "#c62828"),
    ]:
        ax.scatter(x, gain, s=30, color=col)
        if len(x) > 2 and np.ptp(x) > 0:
            b = np.polyfit(x, gain, 1)
            xs = np.linspace(x.min(), x.max(), 20)
            ax.plot(xs, np.polyval(b, xs), color=col, lw=1.6, alpha=.7)
        ax.set_xlabel(lab)
        ax.set_title(f"rho = {rho:+.2f}", fontsize=10)
        ax.axhline(0, ls="--", lw=1, color="gray")
    axes[0].set_ylabel("best-of-N selection gain")
    fig.suptitle(f"H3 — contrast {contrast:+.2f} [{cci[0]:+.2f}, {cci[1]:+.2f}]", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    print(f"figure -> {path}")


if __name__ == "__main__":
    raise SystemExit(main())
