"""Discrimination metrics (§4.4). numpy only — runs without a simulator.

The headline numbers:
  auroc(S, N) and auroc(S, G), reported separately
  asymmetry_ratio  = margin(S, G) / margin(S, N)
  discrimination_slope = d(score)/d(magnitude) as magnitude -> 0

Every estimator here has a bootstrap companion. A paper about measurement
quality with weak statistics is an obvious kill shot (§4.4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import numpy as np

ArrayLike = Sequence[float] | np.ndarray


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks, ties shared. Equivalent to scipy.stats.rankdata(method='average')."""
    x = np.asarray(x, dtype=float)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def auroc(pos: ArrayLike, neg: ArrayLike) -> float:
    """P(score(pos) > score(neg)), ties counted as 1/2.

    `pos` is the successful condition, `neg` the failure condition. 0.5 is
    chance; below 0.5 means the model prefers the failure.
    """
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    ranks = _rankdata(np.concatenate([pos, neg]))
    r_pos = ranks[: pos.size].sum()
    return float((r_pos - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def margin(pos: ArrayLike, neg: ArrayLike, kind: Literal["raw", "standardized"] = "standardized") -> float:
    """Score separation between two conditions.

    PREREGISTRATION DECISION POINT. `standardized` (Cohen's d, pooled SD) is
    the default because the ladder spans models whose score scales differ by
    orders of magnitude, and a raw mean difference is not comparable across
    rungs. `raw` is kept because the asymmetry ratio is easier to read when
    both conditions come from one model. Fix the choice in PREREGISTRATION.md
    before the full sweep and do not switch afterwards.
    """
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    diff = float(pos.mean() - neg.mean())
    if kind == "raw":
        return diff
    n1, n2 = pos.size, neg.size
    if n1 < 2 or n2 < 2:
        return float("nan")
    pooled = np.sqrt(((n1 - 1) * pos.var(ddof=1) + (n2 - 1) * neg.var(ddof=1)) / (n1 + n2 - 2))
    if pooled == 0:
        return float("inf") if diff != 0 else 0.0
    return diff / float(pooled)


def asymmetry_ratio(
    s: ArrayLike,
    n: ArrayLike,
    g: ArrayLike,
    kind: Literal["raw", "standardized"] = "standardized",
    eps: float = 1e-6,
) -> float:
    """margin(S, G) / margin(S, N) — the headline number (§4.4).

    Large values mean the model separates gross failures well and near-misses
    poorly, which is H1. A value near 1 means no asymmetry.

    The denominator is where this gets delicate: if near-miss discrimination is
    at chance the margin is ~0 and the ratio explodes. `eps` floors it, but a
    ratio computed off a near-zero denominator should be reported as a bound,
    not a point estimate — check the S-vs-N CI before quoting it.
    """
    m_g = margin(s, g, kind)
    m_n = margin(s, n, kind)
    if abs(m_n) < eps:
        m_n = eps if m_n >= 0 else -eps
    return float(m_g / m_n)


@dataclass
class SlopeFit:
    slope: float
    intercept: float
    n_points: int
    max_magnitude: float


def discrimination_slope(
    magnitude: ArrayLike,
    score: ArrayLike,
    knee: float | None = None,
    min_points: int = 6,
) -> SlopeFit:
    """d(score)/d(intervention magnitude), evaluated near zero (§4.4).

    OLS over the points with magnitude <= `knee`. The restriction is the point:
    the dose-response curve is expected to be flat near the origin and steep
    further out, and a global fit averages the two away. `knee` defaults to the
    median magnitude, widened if that leaves too few points to fit.
    """
    m = np.asarray(magnitude, dtype=float)
    y = np.asarray(score, dtype=float)
    if m.size != y.size:
        raise ValueError("magnitude and score must be the same length")
    if knee is None:
        knee = float(np.median(m))
    mask = m <= knee
    if mask.sum() < min_points:
        # Widen to the `min_points` smallest magnitudes rather than fail.
        cutoff = np.sort(np.unique(m))
        for c in cutoff:
            mask = m <= c
            if mask.sum() >= min_points:
                knee = float(c)
                break
    mm, yy = m[mask], y[mask]
    if mm.size < 2 or np.ptp(mm) == 0:
        return SlopeFit(float("nan"), float("nan"), int(mm.size), float(knee))
    A = np.column_stack([mm, np.ones_like(mm)])
    (slope, intercept), *_ = np.linalg.lstsq(A, yy, rcond=None)
    return SlopeFit(float(slope), float(intercept), int(mm.size), float(knee))


def calibration_curve(score: ArrayLike, success: ArrayLike, n_bins: int = 10):
    """Empirical success rate per score bin (§4.4). Returns (centers, rates, counts)."""
    s = np.asarray(score, dtype=float)
    y = np.asarray(success, dtype=float)
    edges = np.linspace(s.min(), s.max(), n_bins + 1)
    idx = np.clip(np.digitize(s, edges[1:-1]), 0, n_bins - 1)
    centers, rates, counts = [], [], []
    for b in range(n_bins):
        m = idx == b
        centers.append(0.5 * (edges[b] + edges[b + 1]))
        counts.append(int(m.sum()))
        rates.append(float(y[m].mean()) if m.any() else float("nan"))
    return np.array(centers), np.array(rates), np.array(counts)


def bootstrap_ci(
    stat: Callable[..., float],
    *samples: ArrayLike,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    paired: bool = False,
) -> tuple[float, float, float]:
    """(point_estimate, lo, hi) by percentile bootstrap.

    Each sample is resampled independently with replacement, which is right for
    condition-wise metrics like AUROC. Set `paired=True` when the samples are
    aligned per-triplet (same task, same instance) and must be resampled
    together — that is the correct choice for matched S/N/G data, since the
    triplet is the independent unit, not the trajectory.
    """
    arrs = [np.asarray(s, dtype=float) for s in samples]
    point = float(stat(*arrs))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)

    if paired:
        n = arrs[0].size
        if any(a.size != n for a in arrs):
            raise ValueError("paired bootstrap requires equal-length samples")

    for b in range(n_boot):
        if paired:
            idx = rng.integers(0, arrs[0].size, arrs[0].size)
            resampled = [a[idx] for a in arrs]
        else:
            resampled = [a[rng.integers(0, a.size, a.size)] for a in arrs]
        try:
            boots[b] = stat(*resampled)
        except (ValueError, ZeroDivisionError):
            boots[b] = np.nan

    boots = boots[np.isfinite(boots)]
    if boots.size == 0:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


# --- H2: is the model scoring appearance or predicate satisfaction? (§4.4) ---


@dataclass
class H2Result:
    beta_visual: float
    beta_outcome: float
    partial_r2_visual: float
    partial_r2_outcome: float
    r2_full: float
    n: int

    @property
    def appearance_dominates(self) -> bool:
        """H2 confirmed: visual distance explains the score, outcome does not."""
        return self.partial_r2_visual > self.partial_r2_outcome


def h2_regression(score_delta: ArrayLike, visual_distance: ArrayLike, outcome_delta: ArrayLike) -> H2Result:
    """Regress reward-model score delta on visual distance, controlling for outcome.

    Run this once per frozen encoder (DINOv2, SigLIP) and report separately —
    the choice of encoder is itself a confound (§4.4).

    Predictors are z-scored so the two betas are directly comparable. Partial R²
    is the drop in R² from dropping that predictor, which is the quantity the
    hypothesis is actually about: how much of the score is explained by
    appearance that outcome cannot explain, and vice versa.
    """
    y = np.asarray(score_delta, dtype=float)
    x1 = np.asarray(visual_distance, dtype=float)
    x2 = np.asarray(outcome_delta, dtype=float)
    if not (y.size == x1.size == x2.size):
        raise ValueError("all inputs must be the same length")

    def _z(a: np.ndarray) -> np.ndarray:
        sd = a.std()
        return (a - a.mean()) / sd if sd > 0 else np.zeros_like(a)

    x1z, x2z = _z(x1), _z(x2)

    def _r2(X: np.ndarray) -> tuple[float, np.ndarray]:
        A = np.column_stack([X, np.ones(y.size)]) if X.size else np.ones((y.size, 1))
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ coef
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1.0 - float((resid**2).sum()) / ss_tot if ss_tot > 0 else float("nan")
        return r2, coef

    r2_full, coef = _r2(np.column_stack([x1z, x2z]))
    r2_no_visual, _ = _r2(x2z.reshape(-1, 1))
    r2_no_outcome, _ = _r2(x1z.reshape(-1, 1))

    return H2Result(
        beta_visual=float(coef[0]),
        beta_outcome=float(coef[1]),
        partial_r2_visual=float(r2_full - r2_no_visual),
        partial_r2_outcome=float(r2_full - r2_no_outcome),
        r2_full=float(r2_full),
        n=int(y.size),
    )


# --- H3: the double dissociation (§4.5) ---


@dataclass
class DissociationResult:
    rho_near_miss: float
    rho_overall: float
    n_variants: int
    ci_near_miss: tuple[float, float] | None = None
    ci_overall: tuple[float, float] | None = None

    def verdict(self, predict_min: float, flat_max: float) -> str:
        """Thresholds come from PREREGISTRATION.md — do not pick them here.

        "Flat" is judged on the CI when one is available, not on the point
        estimate: at ladder sizes in the 15-20 range the sampling noise on a
        null correlation is large enough that a point estimate alone cannot
        distinguish flat from weakly-sloped. See `flat_arm_power`.
        """
        predicts = self.rho_near_miss >= predict_min
        if self.ci_overall is not None:
            lo, hi = self.ci_overall
            flat = abs(self.rho_overall) <= flat_max and lo <= 0.0 <= hi
        else:
            flat = abs(self.rho_overall) <= flat_max

        if predicts and flat:
            return "double dissociation"
        if predicts:
            return "both predict — no contribution (§4.5)"
        return "near-miss does not predict — H3 fails"


def flat_arm_power(n_variants: int, flat_max: float = 0.3, n_sim: int = 20000, seed: int = 0) -> float:
    """P(|rho| > flat_max) when the predictor is truly uncorrelated.

    This is the probability of *failing to see flatness that is really there* —
    i.e. of concluding "both predict, no contribution" when overall accuracy
    genuinely carries no signal. At n=16 with flat_max=0.3 it is about 0.25,
    which is uncomfortably high for the central claim of the paper (§4.5).

    Three ways out, in order of preference: extend the ladder (n=40 brings it
    to ~0.06), require the flat arm's CI to contain zero rather than testing
    the point estimate, or report the contrast between the two rhos as a
    paired difference with its own CI instead of thresholding each separately.
    Decide which in PREREGISTRATION.md, before the sweep.
    """
    rng = np.random.default_rng(seed)
    x = np.arange(n_variants, dtype=float)
    hits = 0
    for _ in range(n_sim):
        if abs(spearman(x, rng.normal(0, 1, n_variants))) > flat_max:
            hits += 1
    return hits / n_sim


def spearman(a: ArrayLike, b: ArrayLike) -> float:
    ra, rb = _rankdata(np.asarray(a, dtype=float)), _rankdata(np.asarray(b, dtype=float))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def double_dissociation(
    downstream_gain: ArrayLike,
    near_miss_auroc: ArrayLike,
    overall_accuracy: ArrayLike,
    n_boot: int = 2000,
    seed: int = 0,
) -> DissociationResult:
    """The H3 test. One point per reward-model variant, not per episode (§4.3).

    Near-miss discrimination must predict downstream gain AND overall accuracy
    must fail to. If both predict, there is no contribution — RoboReward already
    published that reward accuracy correlates with RL performance.

    CIs are bootstrapped over *variants*, resampled jointly so both rhos are
    computed on the same resampled ladder. That pairing matters: the claim is
    about the contrast between the two correlations, and resampling them
    independently would overstate the precision of that contrast.
    """
    gain = np.asarray(downstream_gain, dtype=float)
    near = np.asarray(near_miss_auroc, dtype=float)
    overall = np.asarray(overall_accuracy, dtype=float)
    if not (gain.size == near.size == overall.size):
        raise ValueError("all three inputs must have one entry per ladder variant")

    if gain.size < 15:
        import warnings

        warnings.warn(
            f"H3 correlation over {gain.size} variants. §4.3 calls for 15-20 — a "
            "correlation on a handful of points is dismissed in one sentence. Note "
            "that even at 16 the flat arm is underpowered; see flat_arm_power().",
            stacklevel=2,
        )

    ci_near = ci_overall = None
    if n_boot > 0 and gain.size >= 4:
        rng = np.random.default_rng(seed)
        bn = np.empty(n_boot)
        bo = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, gain.size, gain.size)
            bn[b] = spearman(gain[idx], near[idx])
            bo[b] = spearman(gain[idx], overall[idx])
        bn, bo = bn[np.isfinite(bn)], bo[np.isfinite(bo)]
        if bn.size:
            ci_near = tuple(np.percentile(bn, [2.5, 97.5]))
        if bo.size:
            ci_overall = tuple(np.percentile(bo, [2.5, 97.5]))

    return DissociationResult(
        rho_near_miss=spearman(gain, near),
        rho_overall=spearman(gain, overall),
        n_variants=int(gain.size),
        ci_near_miss=ci_near,
        ci_overall=ci_overall,
    )
