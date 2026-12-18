#!/usr/bin/env python3
"""Analyses answering the rebuttal reviewers' questions. Post hoc, labelled as such.

Each section answers one question, is recomputed from saved score files and
writes into results/rebuttal_checks.json, so sections can be rerun separately as
their inputs arrive. No judge is re-run here.

  sweep       Non-monotonicity and band stability under a dense sweep, and whether
              the gap survives on the monotone instances alone.
  state       Boundary multiples against object-to-goal distance (and, for tasks
              with no placement target, against how far any object moved), after
              accounting for task identity.
  bounds      The matched-distance failure coefficient: which completion-sensitive
              effects its interval still allows.
  screen      The suite-level gap with every judge configuration, under other
              screen thresholds, and with the screen fixed on separate instances.
  estimators  Instance-paired ranking accuracy and pooled AUROC on the same rows.
  repair      Fine-tuning gains across seeds and a second held-out suite.
  policy      Best-of-3 on pools drawn directly from OpenVLA's own rollouts.
  variants    The gap under other push directions and timings, a larger image and
              a wrist camera, each against +x/50%/256 px on the same instances.
  tolerance   Whether stating the numeric tolerance in the prompt changes anything.
  percept     Near-misses in pixels, and whether task difficulty follows them.
  visibility  The near/gross gap between failures whose image changed by a similar
              amount, and without near-band failures that land far away.

Estimators are imported wherever the paper already has one. `Band` is the main new
piece: the same AUROC computed under instance weights, so that a bootstrap can
share one draw of instances across judges and run in microseconds per replicate.
main() asserts it reproduces `h3.rung_metrics` on every pooled and long-horizon
score file before anything else runs.
"""

from __future__ import annotations

import argparse
import collections
import functools
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analyze"))
import core_judge_set as cjs  # noqa: E402
import expanded_tasks as ex  # noqa: E402
import final_labels as fl  # noqa: E402
import h2_controls_all as h2c  # noqa: E402
import h3_experiment as h3  # noqa: E402
import natural_analysis as na  # noqa: E402
import repair_analysis as ra  # noqa: E402
import selection_regime as sr  # noqa: E402
from nearmiss import metrics  # noqa: E402
from nearmiss import resolution as res  # noqa: E402
from nearmiss.boundary import PERTURB_SPECS, SEARCH_ITERS  # noqa: E402
from nearmiss.config import (  # noqa: E402
    FUNCTIONAL_MIN, GROSS_MIN_MULT, NEAR_MAX_MULT, REPAIR_SPLITS,
)

OUT = ROOT / "results" / "rebuttal_checks.json"
SUITES = {"libero_spatial": "results/pooled_spatial", "libero_object": "results/pooled_object",
          "libero_goal": "results/pooled_goal"}
POOLED = dict(SUITES)  # the submission's labels, whatever --variant points SUITES at
# The long-horizon suite was not rescored in November; these are the July files.
LONG = {"libero_10_r2": "results/ladder_10_r2", "libero_10_trunc_r2": "results/ladder_10_trunc_r2"}
API = ["gpt55_binary", "gpt55_zs", "claude_binary", "claude_zs"]
# Gemini 4 Argon, scored on 2026-11-11 for reviewer 6T2i's Q4 (a third API family). It enters only the per-judge
# sections that the Q4 answer quotes (bounds: the pushed-success penalty); the cross-judge sections (screen,
# estimators, visibility, sweep sensitivity) keep the judge set the other replies report.
API_LATE = ["gemini_binary", "gemini_zs"]
VARIANTS = ["dir_py", "dir_mx", "ramp25", "ramp75", "cam512", "wrist"]
# The label reading of the pools in use (--variant), or None for the submission's labels.
LABELS = None
THRESHOLDS = [None, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
TOLERANCE_PAIRS = {"q3vl8_binary_tol": "q3vl8_binary", "7b_binary_tol": "7b_binary",
                   "7b_rubric_tol": "7b_rubric", "roboreward8b_ours_tol": "roboreward8b_ours",
                   "gpt55_binary_tol": "gpt55_binary", "gpt55_zs_tol": "gpt55_zs",
                   "claude_binary_tol": "claude_binary", "claude_zs_tol": "claude_zs"}
# Two tolerance runs. The first stated each task's median offset at the first failing push, looser than the
# predicate on 8 of 10 Spatial tasks (src/nearmiss/data/task_tolerance_first_failure.json), local judges
# only. The second states the values the human raters saw (task_tolerance.json) and adds the API judges.
TOL_RUNS = {"corrected": "results/tol2_{short}", "first_values": "results/tol_{short}"}
TOL_API_DIR = "results/tol_api"  # API judges, corrected values only; files are per pool
TOL_API_FILE = {"gpt55_binary_tol": "gpt_55_binary_tol", "gpt55_zs_tol": "gpt_55_zs_tol",
                "claude_binary_tol": "claude_opus_5_5_binary_tol", "claude_zs_tol": "claude_opus_5_5_zs_tol"}
NAN = float("nan")
_SPEC = PERTURB_SPECS["terminal_offset"]
# The bisection's own resolution: it cannot place a boundary more finely than this.
BISECT_BRACKET = (_SPEC["hi"] - _SPEC["lo"]) / 2 ** SEARCH_ITERS
NEAR_RUNGS, GROSS_RUNGS = (1.0, 1.15, 1.35), (2.5, 4.0)


# ----------------------------------------------------------------------- loading
def clean(rows):
    """Drop rows with no score (API parse failures); a NaN would poison every rank."""
    return [r for r in rows if r["score"] == r["score"]]


def load(directory, judge):
    p = ROOT / directory / f"scores_{judge}.json"
    return clean(json.loads(p.read_text())) if p.exists() else None


def key(r):
    return (r["task_id"], r["demo"])


def restrict(rows, keys):
    keys = set(keys)
    return [r for r in rows if key(r) in keys]


def judges_of(suite):
    return ex.ALL + API if suite in SUITES else [
        p.stem.removeprefix("scores_") for p in sorted((ROOT / LONG[suite]).glob("scores_*.json"))]


def ci(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return [float(x) for x in np.percentile(a, [2.5, 97.5])] if len(a) else [NAN, NAN]


def mean(xs):
    xs = [x for x in xs if x == x]
    return float(np.mean(xs)) if xs else NAN


def boot_weights(n, n_boot, seed):
    """Instance resamples as multiplicities: one row per replicate."""
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float)


# -------------------------------------------------------------- weighted AUROC
def _mann_whitney(pos_hist, neg_hist):
    tp, tn = pos_hist.sum(), neg_hist.sum()
    if tp == 0 or tn == 0:
        return NAN
    below = np.cumsum(neg_hist) - neg_hist
    return float((pos_hist * (below + 0.5 * neg_hist)).sum() / (tp * tn))


class Band:
    """One band of failures for one judge, ready to score under instance weights.

    Three estimators on the same rows. `auroc` is the paper's (h3.rung_metrics):
    each failure brings its own instance's success into the pool. `auroc_once` is
    the conventional pooled AUROC: each success counts once. `paired` is the
    instance-paired ranking accuracy: P(success beats a failure of its own
    instance), averaged per instance. All count ties as 1/2.
    """

    def __init__(self, S, table, index):
        ks = [k for k in table if k in index]
        self.idx = np.array([index[k] for k in ks for _ in table[k]], dtype=int)
        s = np.array([S[k] for k in ks for _ in table[k]], float)
        f = np.array([x for k in ks for x in table[k]], float)
        self.k_idx = np.array([index[k] for k in ks], dtype=int)
        k_s = np.array([S[k] for k in ks], float)
        self.k_acc = np.array([np.mean([(S[k] > x) + 0.5 * (S[k] == x) for x in table[k]])
                               for k in ks], float)
        u = np.unique(np.concatenate([s, f]))
        self.n_u = len(u)
        self.si, self.fi, self.ksi = (np.searchsorted(u, s), np.searchsorted(u, f),
                                      np.searchsorted(u, k_s))
        self.n = len(f)

    def auroc(self, w):
        wp = w[self.idx]
        return _mann_whitney(np.bincount(self.si, wp, self.n_u), np.bincount(self.fi, wp, self.n_u))

    def auroc_once(self, w):
        return _mann_whitney(np.bincount(self.ksi, w[self.k_idx], self.n_u),
                             np.bincount(self.fi, w[self.idx], self.n_u))

    def paired(self, w):
        ww = w[self.k_idx]
        t = ww.sum()
        return float((ww * self.k_acc).sum() / t) if t > 0 else NAN


class Cell:
    """A judge's rows split into instances, with bands and pairing as rung_metrics."""

    def __init__(self, rows):
        self.rows = rows
        self.S = {key(r): r["score"] for r in rows if r["condition"] == "S"}
        self.near, self.gross = collections.defaultdict(list), collections.defaultdict(list)
        for r in rows:
            k, m = key(r), r.get("boundary_multiple")
            if r["condition"] != "F" or k not in self.S or m is None:
                continue
            if m <= NEAR_MAX_MULT:
                self.near[k].append(r["score"])
            elif m >= GROSS_MIN_MULT:
                self.gross[k].append(r["score"])
        self.keys = sorted(set(self.near) | set(self.gross))

    def bind(self, index):
        return Bound(self, index)


class Bound:
    def __init__(self, cell, index):
        self.near = Band(cell.S, cell.near, index)
        self.gross = Band(cell.S, cell.gross, index)
        self.size = len(index)

    def gap(self, w, est="auroc"):
        return getattr(self.gross, est)(w) - getattr(self.near, est)(w)

    def point(self, est="auroc"):
        w = np.ones(self.size)
        n, g = getattr(self.near, est)(w), getattr(self.gross, est)(w)
        return {"near": n, "gross": g, "gap": g - n}

    def boots(self, weights, est="auroc"):
        return np.array([self.gap(w, est) for w in weights])


def cell_summary(rows, n_boot=1000, seed=0):
    """near, gross, gap with an instance-bootstrap interval, or None if nothing to pair."""
    c = Cell(rows)
    if len(c.keys) < 2:
        return None
    b = c.bind({k: i for i, k in enumerate(c.keys)})
    out = b.point()
    out["gap_ci"] = ci(b.boots(boot_weights(len(c.keys), n_boot, seed)))
    out["n_inst"], out["n_near"], out["n_gross"] = len(c.keys), b.near.n, b.gross.n
    return out


def selection_arrays(rows):
    """{instance: (win prob against gross pool, win prob against near pool)}, as paired_drop."""
    easy = sr.instance_pools(rows, GROSS_MIN_MULT, 99.0)
    hard = sr.instance_pools(rows, 1.0, NEAR_MAX_MULT)
    return {k: (sr.instance_win_prob(*easy[k]), sr.instance_win_prob(*hard[k]))
            for k in sorted(set(easy) & set(hard))}


def kept_of_means(pairs):
    """Share of the mean advantage over random kept on near pools (the paper's statistic)."""
    pairs = list(pairs)
    if not pairs:
        return {"n": 0, "gross": NAN, "near": NAN, "kept": NAN, "erased": NAN}
    base = 1 / (1 + sr.N_DISTRACT)
    g, n = np.mean([p[0] for p in pairs]), np.mean([p[1] for p in pairs])
    kept = float((n - base) / (g - base)) if g > base else NAN
    return {"n": len(pairs), "gross": float(g), "near": float(n), "kept": kept, "erased": 1 - kept}


def suite_selection(rows_by_judge):
    """Judge -> (easy, hard) accuracy, for judges with the paper's 10-instance minimum."""
    out = {}
    for j, rows in rows_by_judge.items():
        s = sr.paired_drop(rows, n_boot=1)
        if "easy_acc" in s:
            out[j] = (s["easy_acc"], s["hard_acc"])
    return out


# ------------------------------------------------------------------- gzbz 1: sweep
def persistent_first(mags, ok, run=5):
    """First failure followed by at least `run` consecutive failing grid points."""
    fail = ~ok
    for i in range(len(mags) - run + 1):
        if fail[i:i + run].all():
            return float(mags[i])
    return None


def sweep_instance(r):
    """Dense-sweep statistics for one instance, recomputed from its grid."""
    mags, ok = np.array(r["magnitudes"]), np.array(r["success"]).astype(bool)
    b = r["bisected_boundary"]
    fails = mags[~ok]
    first = float(fails[0]) if len(fails) else None
    out = {"monotone": bool(first is not None and not ok[mags > first].any()),
           "flips": int(np.abs(np.diff(ok.astype(int))).sum())}
    # b is itself a verified failure, so it caps the first failure (as dense_sweep.py).
    ft = min(first, b) if first else b
    # It says nothing about a sustained run, though. A bisection can land on an isolated
    # failure well below the run, and then the run, not b, is the reference. b joins the
    # run only if the run starts within one grid step of it, since b need not be on the grid.
    p = persistent_first(mags, ok)
    pt = b if p is None else (p if p > b + (mags[1] - mags[0]) else min(p, b))
    after = mags > first if first else np.zeros(len(mags), bool)
    # The first failure counted as agreeing with b if the bisection could not have told them apart.
    fb = b if b - ft <= BISECT_BRACKET else ft
    out |= {"first_over_b": ft / b, "sustained_over_b": pt / b,
            "first_within_bracket": bool(b - ft <= BISECT_BRACKET),
            "share_success_past_first": float(ok[after].mean()) if after.any() else 0.0,
            "success_after_sustained": bool(p is not None and ok[mags > p].any()),
            "b_before_sustained_run": bool(p is not None and p > b + (mags[1] - mags[0]))}
    # Written mult * (b / ref): b * mult / b need not equal mult in floating point.
    moved = {name: {m: m * (b / ref) for m in NEAR_RUNGS + GROSS_RUNGS}
             for name, ref in (("first", ft), ("first_bracket", fb), ("sustained", pt))}
    out["near_n"], out["gross_n"] = len(NEAR_RUNGS), len(GROSS_RUNGS)
    out["near_kept"] = {n: sum(1.0 <= d[m] <= NEAR_MAX_MULT for m in NEAR_RUNGS) for n, d in moved.items()}
    out["near_to_gross"] = {n: sum(d[m] >= GROSS_MIN_MULT for m in NEAR_RUNGS) for n, d in moved.items()}
    out["near_below_one"] = {n: sum(d[m] < 1.0 for m in NEAR_RUNGS) for n, d in moved.items()}
    # Against the first failure gross rungs can only move up, so this is informative
    # only against the sustained run, which can start above b.
    out["gross_kept_sustained"] = sum(moved["sustained"][m] >= GROSS_MIN_MULT for m in GROSS_RUNGS)
    return out


def replay_noise_summary():
    """Repeat replays at the sweep's own magnitudes: how much of a flip is noise?"""
    rows = [json.loads(x) for f in sorted((ROOT / "results" / "replay_noise").glob("*.jsonl"))
            for x in f.read_text().splitlines() if x.strip()]
    if not rows:
        return None
    out = {"n_instances": len(rows)}
    for suite in list(SUITES) + ["ALL"]:
        rs = [r for r in rows if suite == "ALL" or r["suite"] == suite]
        if not rs:
            continue
        by = {}
        for kind in ("boundary", "first", "flip", "safe", "deep", "ALL"):
            pts = [p for r in rs for p in r["points"] if kind == "ALL" or p["kind"] == kind]
            if not pts:
                continue
            same = [len(set(p["same_env"])) == 1 for p in pts]
            fresh = [len(set(p["fresh_env"])) == 1 for p in pts]
            allr = [len(set(p["same_env"] + p["fresh_env"])) == 1 for p in pts]
            known = [p for p in pts if p.get("sweep") is not None]
            reprod = [all(x == int(p["sweep"]) for x in p["same_env"] + p["fresh_env"]) for p in known]
            by[kind] = {"n_points": len(pts), "same_env_all_agree": float(np.mean(same)),
                        "fresh_env_all_agree": float(np.mean(fresh)),
                        "all_replays_agree": float(np.mean(allr)),
                        "sweep_outcome_reproduced_every_time": float(np.mean(reprod)) if reprod else NAN}
        b = [p for r in rs for p in r["points"] if p["kind"] == "boundary"]
        out[suite] = {"n_instances": len(rs), "by_kind": by,
                      "boundary_success_rate": float(np.mean([x for p in b for x in p["same_env"] + p["fresh_env"]])),
                      "base_replay_disagrees_with_fresh_env": sum(
                          r["base_success_same_env"] != r["base_success_fresh_env"] for r in rs),
                      "commands_changed_share": float(np.mean([p["commands_changed"] > 1e-9
                                                               for r in rs for p in r["points"]]))}
    return out


def sweep_table(rs):
    """The dense-sweep statistics for one suite's instances."""
    sw = [(r, sweep_instance(r)) for r in rs if "success" in r]
    q = lambda name, a: float(np.quantile([x[name] for _, x in sw], a))  # noqa: E731
    near_n, gross_n = sum(x["near_n"] for _, x in sw), sum(x["gross_n"] for _, x in sw)
    share = lambda d, n: sum(x[d][n] for _, x in sw) / near_n  # noqa: E731
    return {
            "attempted": len(rs),
            "replay_failed": sum(not r["baseline_success"] for r in rs),
            "no_boundary": sum(bool(r["baseline_success"]) and r.get("bisected_boundary") is None
                               for r in rs),
            "swept": len(sw), "monotone": sum(x["monotone"] for _, x in sw),
            "flips_median": float(np.median([x["flips"] for _, x in sw])),
            "first_over_b": {"median": q("first_over_b", .5), "p10": q("first_over_b", .1),
                             "min": q("first_over_b", 0),
                             "within_10pct": float(np.mean([x["first_over_b"] >= .9 for _, x in sw])),
                             "within_bisection_bracket": float(np.mean([x["first_within_bracket"] for _, x in sw]))},
            "sustained_over_b": {"median": q("sustained_over_b", .5), "p10": q("sustained_over_b", .1),
                                 "p90": q("sustained_over_b", .9),
                                 "within_10pct": float(np.mean([abs(x["sustained_over_b"] - 1) <= .1 for _, x in sw])),
                                 "share_b_before_run": float(np.mean([x["b_before_sustained_run"] for _, x in sw])),
                                 "share_success_after_run": float(np.mean([x["success_after_sustained"] for _, x in sw]))},
            "mean_share_success_past_first": float(np.mean([x["share_success_past_first"] for _, x in sw])),
            "near_kept_first": share("near_kept", "first"),
            "near_kept_first_within_bracket": share("near_kept", "first_bracket"),
            "near_kept_sustained": share("near_kept", "sustained"),
            "near_to_gross_first": share("near_to_gross", "first"),
            "near_to_gross_sustained": share("near_to_gross", "sustained"),
            "near_below_one_sustained": share("near_below_one", "sustained"),
            "gross_kept_sustained": sum(x["gross_kept_sustained"] for _, x in sw) / gross_n,
    }


def held_scene_summary(unheld):
    """The same sweep with each instance's scene held fixed, so the push is the only thing changing.

    A repeat check inside each sweep says whether holding the scene worked. The bisected
    boundary is searched afresh, so comparing it with the first sweep's shows how far
    replay noise moves the boundary the pools were built on.
    """
    rows = [json.loads(x) for f in sorted((ROOT / "results" / "dense_sweep_frozen").glob("*.jsonl"))
            for x in f.read_text().splitlines() if x.strip()]
    if not rows:
        return None
    before = {(r["suite"], r["task_id"], r["demo"]): r["bisected_boundary"] for r in unheld
              if r.get("bisected_boundary") is not None}
    out = {}
    for suite in list(SUITES) + ["ALL"]:
        rs = [r for r in rows if suite == "ALL" or r["suite"] == suite]
        if not any("success" in r for r in rs):
            continue
        repeats = [c["sweep"] == c["again"] for r in rs for c in r.get("repeat_check", [])]
        ratio = [r["bisected_boundary"] / before[(r["suite"], r["task_id"], r["demo"])] for r in rs
                 if r.get("bisected_boundary") is not None and (r["suite"], r["task_id"], r["demo"]) in before]
        out[suite] = {**sweep_table(rs),
                      "n_repeat_checks": len(repeats),
                      "repeat_check_agrees": float(np.mean(repeats)) if repeats else NAN,
                      "boundary_over_first_sweep": {
                          "n": len(ratio), **(quantiles(ratio) or {}),
                          "within_10pct": float(np.mean([abs(x - 1) <= .1 for x in ratio])) if ratio else NAN}}
    return out


# The held-scene sweep with every reading of the predicate recorded (dense_sweep.py --freeze-scene, written to
# results/dense_sweep_labels; each instance has its own scene seed). It answers gzbz 1 under each label, and
# measures against the boundary the scored rollouts were pushed by, not the sweep's own re-bisected one.
SWEEP_FIELDS = {"any_step": "success_any_step", "final": "success_final", "settled": "success_settled"}
REPEAT_FIELDS = {"any_step": ("sweep", "again"), "final": ("sweep_final", "again_final"),
                 "settled": ("sweep_settled", "again_settled")}
READINGS = ("any_step", "final", "settled", "agreed")


def grid_under(r, label):
    """(magnitudes, outcomes) of one held-scene sweep under a reading. Agreed keeps the points where the final
    and settled readings agree, as the agreed pools keep only such rollouts."""
    m = np.asarray(r["magnitudes"], float)
    if label == "agreed":
        f, s = np.asarray(r["success_final"], bool), np.asarray(r["success_settled"], bool)
        return m[f == s], f[f == s]
    return m, np.asarray(r[SWEEP_FIELDS[label]], bool)


def label_dir(label, suite):
    return POOLED[suite] if label == "any_step" else f"results/relabeled/{label}/{suite.removeprefix('libero_')}"


def pool_references(label):
    """For each instance the label's pool keeps: (pool b, rung), and its failures as (stored multiple, multiple).

    Pool b is the boundary the scored rollouts were pushed by. The rung is the multiple of it the label's pool
    divides by: 1.0 unless one of the instance's own rollouts changed label (final_labels.first_failure)."""
    refs, fails = {}, {}
    for suite, (_, pools) in fl.SUITES.items():
        replays = fl.load_replays(ROOT / "results" / "final_labels", pools)
        by = collections.defaultdict(list)
        for r in load(label_dir(label, suite), "7b_binary"):
            by[key(r)].append(r)
        for k, rs in by.items():
            b_pool = {replays[r["traj_id"]]["stored_boundary"] for r in rs}
            assert len(b_pool) == 1, (suite, k, b_pool)
            if b_pool == {None}:
                continue  # the pool found no boundary, so the instance has only its success
            stored = lambda r: r.get("stored_multiple", r["boundary_multiple"])  # noqa: E731
            rungs = {round(stored(r) / r["boundary_multiple"], 4) for r in rs if r["condition"] != "S"}
            assert len(rungs) <= 1, (suite, k, rungs)
            refs[(suite, *k)] = (b_pool.pop(), rungs.pop() if rungs else 1.0)
            fails[(suite, *k)] = [(stored(r), r["boundary_multiple"]) for r in rs if r["condition"] == "F"]
    return refs, fails


def sweep_under(r, label, ref=None, fail_rows=()):
    """One instance's held-scene sweep under a reading, against the pool's boundary where the pool keeps it."""
    m, ok = grid_under(r, label)
    if not len(m):
        return None
    fails = m[~ok]
    first = float(fails[0]) if len(fails) else None
    out = {"monotone": bool(first is not None and not ok[m > first].any()),
           "flips": int(np.abs(np.diff(ok.astype(int))).sum()), "has_failure": first is not None}
    if ref is None or first is None:
        return out
    b_pool, rung = ref
    b_ref = b_pool * rung
    sustained = persistent_first(m, ok)
    out |= {"first_over_b": first / b_ref, "first_within_bracket": bool(abs(first - b_ref) <= BISECT_BRACKET),
            "sustained_over_b": sustained / b_ref if sustained else None}
    # Each rendered failure against the sweep's first failure and its sustained run. A reference the bisection
    # couldn't have told apart from the boundary it was built on counts as that boundary, which leaves the
    # pool's own multiple; otherwise stored multiple * (b / reference), never magnitude / reference, so that
    # floating point can't move a rung across a band edge.
    near = [p for p in fail_rows if 1.0 <= p[1] <= NEAR_MAX_MULT]
    gross = [p for p in fail_rows if p[1] >= GROSS_MIN_MULT]
    out["n_near"], out["n_gross"] = len(near), len(gross)
    for name, x in (("first", first), ("sustained", sustained)):
        if x is None:
            continue
        same = abs(x - b_ref) <= BISECT_BRACKET
        mult = [ml if same else ms * (b_pool / x) for ms, ml in near]
        out[f"near_kept_{name}"] = sum(1.0 <= v <= NEAR_MAX_MULT for v in mult)
        out[f"near_below_{name}"] = sum(v < 1.0 for v in mult)
        out[f"near_to_gross_{name}"] = sum(v >= GROSS_MIN_MULT for v in mult)
        out[f"gross_kept_{name}"] = sum((ml if same else ms * (b_pool / x)) >= GROSS_MIN_MULT for ms, ml in gross)
    return out


def repeat_under(r, label):
    """(agrees, next to an outcome change on the grid) for each repeat replay inside one sweep, under a reading.

    These compare labels, not trajectories, and a check far from any change could hardly disagree."""
    m, ok = grid_under(r, label)
    out = []
    for c in r.get("repeat_check", []):
        if label == "agreed":
            agree = (c["sweep_final"], c["sweep_settled"]) == (c["again_final"], c["again_settled"])
        else:
            a, b = REPEAT_FIELDS[label]
            agree = c[a] == c[b]
        i = int(np.argmin(np.abs(m - c["m"]))) if len(m) else None
        edge = i is not None and ((i > 0 and ok[i - 1] != ok[i]) or (i + 1 < len(ok) and ok[i + 1] != ok[i]))
        out.append((bool(agree), bool(edge)))
    return out


def gap_on_subsets(d, subsets, n_boot):
    """The near/gross gap of the functional judges on each named set of instances, from one pool directory."""
    cells, fn = {}, {}
    for j in cjs.CORE + API:
        full = load(d, j)
        if full is None:
            continue
        fn[j] = h3.rung_metrics(full)["gross_auroc"] >= FUNCTIONAL_MIN
        cells[j] = {part: cell_summary(restrict(full, keys), n_boot) for part, keys in subsets.items()}
    summary = {}
    for part in subsets:
        got = [cells[j][part] for j in cells if fn[j] and cells[j][part]]
        summary[part] = {"n_judges": len(got), "mean_gap": mean([c["gap"] for c in got]),
                         "gap_positive": sum(c["gap"] > 0 for c in got),
                         "gap_ci_above_zero": sum(c["gap_ci"][0] > 0 for c in got),
                         "n_inst": max((c["n_inst"] for c in got), default=0)}
    return {"summary": summary, "judges": cells}


def held_scene_labels(n_boot):
    rows = [json.loads(x) for f in sorted((ROOT / "results" / "dense_sweep_labels").glob("*.jsonl"))
            for x in f.read_text().splitlines() if x.strip()]
    if not rows:
        return None
    swept = [r for r in rows if "magnitudes" in r]
    out = {"n_rows": len(rows), "n_swept": len(swept),
           "not_swept": {"replay_failed": sum(not r["baseline_success"] for r in rows),
                         "no_boundary": sum(bool(r["baseline_success"]) and "magnitudes" not in r for r in rows)},
           "bisection_bracket": BISECT_BRACKET, "labels": {}}
    for label in READINGS:
        refs, fails = pool_references(label)
        per = {}
        for r in swept:
            k = (r["suite"], r["task_id"], r["demo"])
            s = sweep_under(r, label, refs.get(k), fails.get(k, ()))
            if s is not None:
                per[k] = (s, repeat_under(r, label))
        suites = {}
        for suite in list(POOLED) + ["ALL"]:
            items = [v for k, v in per.items() if suite == "ALL" or k[0] == suite]
            if not items:
                continue
            S = [s for s, _ in items]
            ref = [s for s in S if "first_over_b" in s]
            sus = [s for s in ref if "near_kept_sustained" in s]
            reps = [x for _, rep in items for x in rep]
            nn, ng = sum(s["n_near"] for s in ref), sum(s["n_gross"] for s in ref)
            nn_s, ng_s = sum(s["n_near"] for s in sus), sum(s["n_gross"] for s in sus)
            tot = lambda name, group: sum(s.get(name, 0) for s in group)  # noqa: E731
            suites[suite] = {
                "swept": len(S), "with_failure": sum(s["has_failure"] for s in S),
                "monotone": sum(s["monotone"] for s in S), "monotone_share": float(np.mean([s["monotone"] for s in S])),
                "flips_median": float(np.median([s["flips"] for s in S])),
                "in_label_pool": len(ref),
                "first_over_b": quantiles([s["first_over_b"] for s in ref]),
                "first_within_10pct": float(np.mean([abs(s["first_over_b"] - 1) <= .1 for s in ref])) if ref else NAN,
                "first_within_bracket": float(np.mean([s["first_within_bracket"] for s in ref])) if ref else NAN,
                "sustained_over_b": quantiles([s["sustained_over_b"] for s in ref]),
                "n_near_rows": nn, "n_gross_rows": ng,
                "near_kept_first": tot("near_kept_first", ref) / nn if nn else NAN,
                "near_below_first": tot("near_below_first", ref) / nn if nn else NAN,
                "near_to_gross_first": tot("near_to_gross_first", ref) / nn if nn else NAN,
                "instances_with_sustained_run": len(sus),
                "near_kept_sustained": tot("near_kept_sustained", sus) / nn_s if nn_s else NAN,
                "near_below_sustained": tot("near_below_sustained", sus) / nn_s if nn_s else NAN,
                "gross_kept_sustained": tot("gross_kept_sustained", sus) / ng_s if ng_s else NAN,
                "repeat_checks": len(reps), "repeat_agree": mean([a for a, _ in reps]),
                "repeat_next_to_change": sum(e for _, e in reps),
                "repeat_agree_next_to_change": mean([a for a, e in reps if e])}
        sens = {}
        for suite in POOLED:
            keys = {k[1:]: s["monotone"] for k, (s, _) in per.items() if k[0] == suite}
            mono = {k for k, v in keys.items() if v}
            sens[suite] = {"n_monotone": len(mono), "n_other": len(keys) - len(mono),
                           **gap_on_subsets(label_dir(label, suite), {"monotone": mono, "non_monotone": set(keys) - mono,
                                                                      "all_swept": set(keys)}, n_boot)}
        out["labels"][label] = {"suites": suites, "sensitivity": sens}
    # The first sweep redrew the scene on every replay and recorded only the any-step reading: monotone shares
    # on the instances both sweeps have.
    unheld = {(r["suite"], r["task_id"], r["demo"]): r for f in sorted((ROOT / "results" / "dense_sweep").glob("*.jsonl"))
              for x in f.read_text().splitlines() if x.strip() for r in [json.loads(x)] if "success" in r}
    held = {(r["suite"], r["task_id"], r["demo"]): sweep_under(r, "any_step")["monotone"] for r in swept}
    out["held_vs_redrawn_any_step"] = {}
    for suite in list(POOLED) + ["ALL"]:
        ks = [k for k in held if k in unheld and (suite == "ALL" or k[0] == suite)]
        out["held_vs_redrawn_any_step"][suite] = {
            "n_shared": len(ks), "monotone_held": sum(held[k] for k in ks),
            "monotone_redrawn": sum(sweep_instance(unheld[k])["monotone"] for k in ks)}
    return out


def sec_sweep(n_boot):
    rows = [json.loads(x) for f in sorted((ROOT / "results" / "dense_sweep").glob("*.jsonl"))
            for x in f.read_text().splitlines() if x.strip()]
    out = {"n_attempted": len(rows), "suites": {}}
    for suite in list(SUITES) + ["ALL"]:
        out["suites"][suite] = sweep_table([r for r in rows if suite == "ALL" or r["suite"] == suite])
    out["replay_noise"] = replay_noise_summary()
    out["held_scene"] = held_scene_summary(rows)
    out["held_scene_labels"] = held_scene_labels(n_boot)
    out["bisection_bracket"] = BISECT_BRACKET
    # Does the near/gross gap depend on the instances whose boundary is clean?
    out["sensitivity"] = {}
    for suite, d in SUITES.items():
        sw = [r for r in rows if r["suite"] == suite and "success" in r]
        mono = {key(r) for r in sw if sweep_instance(r)["monotone"]}
        rest = {key(r) for r in sw} - mono
        cells, fn = {}, {}
        for j in cjs.CORE + API:
            full = load(d, j)
            if full is None:
                continue
            fn[j] = h3.rung_metrics(full)["gross_auroc"] >= FUNCTIONAL_MIN
            cells[j] = {"monotone": cell_summary(restrict(full, mono), n_boot),
                        "non_monotone": cell_summary(restrict(full, rest), n_boot),
                        "all_swept": cell_summary(restrict(full, mono | rest), n_boot)}
        summary = {}
        for part in ("monotone", "non_monotone", "all_swept"):
            got = [cells[j][part] for j in cells if fn[j] and cells[j][part]]
            summary[part] = {"n_judges": len(got), "mean_gap": mean([c["gap"] for c in got]),
                             "gap_positive": sum(c["gap"] > 0 for c in got),
                             "gap_ci_above_zero": sum(c["gap_ci"][0] > 0 for c in got),
                             "n_inst": max((c["n_inst"] for c in got), default=0)}
        out["sensitivity"][suite] = {"n_monotone": len(mono), "n_other": len(rest),
                                     "summary": summary, "judges": cells}
    return out


# ------------------------------------------------------------------- gzbz 2: state
def within_group_rank_corr(x, y, groups):
    """Pearson correlation of ranks taken within each group (task or instance)."""
    groups = np.asarray(groups)
    rx, ry = np.zeros(len(x)), np.zeros(len(y))
    for g in np.unique(groups):
        m = groups == g
        if m.sum() > 1:
            rx[m] = sps.rankdata(x[m]) - (m.sum() + 1) / 2
            ry[m] = sps.rankdata(y[m]) - (m.sum() + 1) / 2
    if rx.std() == 0 or ry.std() == 0:
        return NAN
    return float(np.corrcoef(rx, ry)[0, 1])


def state_table(records, y_name, n_boot=500, seed=0):
    """records: dicts with task_id, demo, multiple and a y value."""
    recs = [r for r in records if r.get(y_name) is not None and r.get("multiple")]
    # (records from perceptibility.json carry "multiple"; score rows are mapped to it.)
    if len(recs) < 10:
        return None
    x = np.array([r["multiple"] for r in recs], float)
    y = np.array([r[y_name] for r in recs], float)
    tasks = np.array([r["task_id"] for r in recs])
    inst = np.array([f"{r['task_id']}|{r['demo']}" for r in recs])
    per_task = {}
    for t in np.unique(tasks):
        m = tasks == t
        if m.sum() >= 5 and len(set(y[m])) > 2:
            per_task[int(t)] = float(sps.spearmanr(x[m], y[m])[0])
    # Share of the within-task variance in y that log(multiple) accounts for.
    dem = lambda a: a - np.array([a[tasks == t].mean() for t in tasks])  # noqa: E731
    lx, dy = dem(np.log(x)), dem(y)
    r_within = float(np.corrcoef(lx, dy)[0, 1])
    # Share of total variance task identity alone accounts for, and with the multiple added.
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2_task = 1 - float((dy ** 2).sum()) / ss_tot
    slope = float((lx * dy).sum() / (lx ** 2).sum())
    r2_full = 1 - float(((dy - slope * lx) ** 2).sum()) / ss_tot
    keys = sorted(set(inst))
    by = collections.defaultdict(list)
    for i, k in enumerate(inst):
        by[k].append(i)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([by[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        boots.append(within_group_rank_corr(x[idx], y[idx], tasks[idx]))
    vals = list(per_task.values())
    return {"n_rollouts": len(recs), "n_tasks": len(np.unique(tasks)), "n_inst": len(keys),
            "rho_pooled_no_task_adjustment": float(sps.spearmanr(x, y)[0]),
            "rho_within_task": within_group_rank_corr(x, y, tasks), "rho_within_task_ci": ci(boots),
            "rho_within_instance": within_group_rank_corr(x, y, inst),
            "pearson_within_task_logmult": r_within,
            "r2_task_only": r2_task, "r2_task_plus_logmult": r2_full,
            "per_task_rho": per_task,
            "per_task_rho_median": float(np.median(vals)) if vals else NAN,
            "per_task_rho_min": min(vals) if vals else NAN, "per_task_rho_max": max(vals) if vals else NAN}


def sec_state(n_boot):
    out = {}
    percept = ROOT / "results" / "perceptibility.json"
    prows = json.loads(percept.read_text())["rows"] if percept.exists() else []
    for suite, d in SUITES.items():
        rows = load(d, "7b_binary")
        recs = [{"task_id": r["task_id"], "demo": r["demo"], "multiple": r.get("boundary_multiple"),
                 "condition": r["condition"],
                 "offset_cm": None if r.get("target_offset_m") is None else r["target_offset_m"] * 100}
                for r in rows if r["condition"] in ("F", "P_ok")]
        out[suite] = {"object_to_goal_cm": state_table(recs, "offset_cm", n_boot),
                      "object_to_goal_cm_failures_only": state_table(
                          [r for r in recs if r["condition"] == "F"], "offset_cm", n_boot)}
        if prows:
            sel = [r for r in prows if r["suite"] == suite]
            # Tasks with no placement target have no goal distance; how far their
            # objects moved is the state change available for every task.
            out[suite]["largest_object_shift_cm"] = state_table(sel, "shift_cm", n_boot)
            out[suite]["manipulated_object_shift_cm"] = state_table(sel, "obj_shift_cm", n_boot)
    return out


# ------------------------------------------------------------------ gzbz 3: bounds
def overlap_band(rows, min_each, trim):
    """h2.common_support, optionally with the extremes of each class trimmed first.

    Untrimmed, one far outlier sets a band edge: on LIBERO-Object task 7 a single
    success at 22.2 cm (the next is 11.1 cm) stretches the band to admit failures
    no success is anywhere near.
    """
    if not trim:
        return h2c.h2.common_support(rows, min_each=min_each)
    ok = [r["target_offset_m"] for r in rows if r["condition"] == "P_ok"]
    fa = [r["target_offset_m"] for r in rows if r["condition"] == "F"]
    if len(ok) < min_each or len(fa) < min_each:
        return None
    lo = max(np.quantile(ok, trim), np.quantile(fa, trim))
    hi = min(np.quantile(ok, 1 - trim), np.quantile(fa, 1 - trim))
    if hi <= lo or sum(lo <= x <= hi for x in ok) < min_each or sum(lo <= x <= hi for x in fa) < min_each:
        return None
    return float(lo), float(hi)


def within_task_gap(S, perturbed, n_boot, seed=3, min_each=3, trim=0.0):
    """Extra penalty for failing at matched distance, compared only within a task.

    h2.matched_support_gap fits one line across a suite, so a success and a failure
    at the same distance can come from different tasks, where that distance means
    something else: on LIBERO-Object a 15 cm offset can be inside one basket and far
    outside another's target. Here each task gets its own common-support band and
    its own distance slope (residualising score drop and the failure indicator on
    distance within the task), and the coefficient pools those within-task contrasts.
    The bands are fixed on the full sample and held across replicates, as in h2.
    """
    have = h2c.with_displacement(perturbed)
    bands = {}
    for t in sorted({r["task_id"] for r in have}):
        b = overlap_band([r for r in have if r["task_id"] == t], min_each, trim)
        if b is not None:
            bands[t] = b
    sel = [r for r in have if r["task_id"] in bands
           and bands[r["task_id"]][0] <= r["target_offset_m"] <= bands[r["task_id"]][1]]
    if not sel:
        return None

    def stat(rows):
        num = den = 0.0
        for t in bands:
            rs = [r for r in rows if r["task_id"] == t]
            f = np.array([float(r["condition"] == "F") for r in rs])
            if len(rs) < 4 or f.std() == 0:
                continue
            y = np.array([S[key(r)]["score"] - r["score"] for r in rs], float)
            X = np.column_stack([[r["target_offset_m"] for r in rs], np.ones(len(rs))])
            ry = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
            rf = f - X @ np.linalg.lstsq(X, f, rcond=None)[0]
            num += float((rf * ry).sum())
            den += float((rf ** 2).sum())
        return num / den if den > 0 else NAN

    pt, lo, hi = h2c.h2.bootstrap_over_instances(sel, stat, n_boot=n_boot, seed=seed)
    n_ok = sum(r["condition"] == "P_ok" for r in sel)
    return {"n_tasks": len(bands), "n_ok_in_band": n_ok,
            "n_failed_in_band": sum(r["condition"] == "F" for r in sel),
            # Too little real overlap to quote: a handful of successes or a single task.
            "thin": bool(n_ok < 20 or len(bands) < 3),
            "bands_cm": {str(t): [b[0] * 100, b[1] * 100] for t, b in bands.items()},
            "estimate": [pt, lo, hi]}


def bound_of(gap, drop_gross):
    """Which completion-sensitive effects an interval still allows, in score and as a share."""
    est, lo, hi = gap["estimate"]
    se = (hi - lo) / 3.92
    # In the judge's own units: 1.0 would mean failing at matched distance costs as
    # much as the whole success-to-gross drop.
    return {"largest_compatible": hi, "smallest_compatible": lo,
            "min_detectable_80pct_power": 2.8 * se,
            "largest_as_share_of_gross_drop": hi / drop_gross if drop_gross > 0 else NAN,
            "min_detectable_as_share_of_gross_drop": 2.8 * se / drop_gross if drop_gross > 0 else NAN}


def sec_bounds(n_boot):
    out = {}
    for suite, d in SUITES.items():
        out[suite] = {}
        for j in ex.ALL + API + API_LATE:
            rows = load(d, j)
            if rows is None:
                continue
            m = h3.rung_metrics(rows)
            S = {key(r): r for r in rows if r["condition"] == "S"}
            pert = [r for r in rows if r["condition"] in ("F", "P_ok") and key(r) in S]
            cell = {"functional": bool(m["gross_auroc"] >= FUNCTIONAL_MIN),
                    "gross_auroc": m["gross_auroc"], "near_auroc": m["near_auroc"],
                    "control_effect": list(h2c.control_effect(S, pert, n_boot=n_boot)),
                    "matched_gap": h2c.matched_gap(S, pert, n_boot=n_boot)}
            F = [r for r in pert if r["condition"] == "F"]
            drop = lambda fs: mean([S[key(r)]["score"] - r["score"] for r in fs])  # noqa: E731
            near = [r for r in F if r.get("boundary_multiple", 9) <= NEAR_MAX_MULT]
            gross = [r for r in F if r.get("boundary_multiple", 0) >= GROSS_MIN_MULT]
            cell["drop_near"], cell["drop_gross"] = drop(near), drop(gross)
            if cell["matched_gap"]:
                cell["bound"] = bound_of(cell["matched_gap"], cell["drop_gross"])
            cell["within_task_gap"] = within_task_gap(S, pert, n_boot)
            if cell["within_task_gap"]:
                cell["bound_within_task"] = bound_of(cell["within_task_gap"], cell["drop_gross"])
            cell["within_task_gap_trimmed"] = within_task_gap(S, pert, n_boot, trim=0.05)
            if cell["within_task_gap_trimmed"]:
                cell["bound_within_task_trimmed"] = bound_of(cell["within_task_gap_trimmed"], cell["drop_gross"])
            out[suite][j] = cell
    return out


# ------------------------------------------------------------------ gzbz 4: screen
def split_half(cells, win, task_of, universe, n_splits, seed=0):
    """Fix the screen on one half of the instances, measure on the other.

    Instances are split within each task. Both directions of every split count, so
    each instance is measured exactly once per split.
    """
    index = {k: i for i, k in enumerate(universe)}
    bound = {j: c.bind(index) for j, c in cells.items()}
    by_task = collections.defaultdict(list)
    for k in universe:
        by_task[task_of(k)].append(index[k])
    rng = np.random.default_rng(seed)
    gaps, n_pass, n_pos, kept = [], [], [], []
    passes = collections.Counter()
    judge_gap = collections.defaultdict(list)
    total = 0
    for _ in range(n_splits):
        a = np.zeros(len(universe))
        for ids in by_task.values():
            ids = rng.permutation(ids)
            a[ids[: len(ids) // 2]] = 1.0
        for scr, ev in ((a, 1 - a), (1 - a, a)):
            total += 1
            passed = [j for j, b in bound.items() if b.gross.auroc(scr) >= FUNCTIONAL_MIN]
            g = {j: bound[j].gap(ev) for j in passed}
            for j in passed:
                passes[j] += 1
                judge_gap[j].append(g[j])
            vals = [v for v in g.values() if v == v]
            gaps.append(mean(vals))
            n_pass.append(len(passed))
            n_pos.append(sum(v > 0 for v in vals))
            ev_keys = {universe[i] for i in np.nonzero(ev)[0]}
            sel = []
            for j in passed:
                w = [v for k, v in win.get(j, {}).items() if k in ev_keys]
                if len(w) >= 10:
                    sel.append((float(np.mean([x[0] for x in w])), float(np.mean([x[1] for x in w]))))
            kept.append(kept_of_means(sel)["kept"])
    return {"n_evaluations": total, "mean_gap_on_other_half": mean(gaps),
            "mean_gap_range_2p5_97p5": ci(gaps),
            "share_of_splits_mean_gap_positive": float(np.mean([g > 0 for g in gaps if g == g])),
            "mean_judges_passing": float(np.mean(n_pass)),
            "mean_judges_with_positive_gap": float(np.mean(n_pos)),
            "mean_kept": mean(kept),
            "judge_pass_rate": {j: passes[j] / total for j in cells},
            "judge_mean_gap_when_passed": {j: mean(v) for j, v in judge_gap.items()}}


def sec_screen(n_boot, n_splits):
    out = {}
    for suite in list(SUITES) + list(LONG):
        d = SUITES.get(suite) or LONG[suite]
        rows = {j: load(d, j) for j in judges_of(suite)}
        rows = {j: r for j, r in rows.items() if r}
        cells = {j: Cell(r) for j, r in rows.items()}
        universe = sorted({k for c in cells.values() for k in c.keys})
        index = {k: i for i, k in enumerate(universe)}
        bound = {j: c.bind(index) for j, c in cells.items()}
        pt = {j: b.point() for j, b in bound.items()}
        weights = boot_weights(len(universe), n_boot, 0)
        boots = {j: b.boots(weights) for j, b in bound.items()}
        selection = suite_selection(rows)
        by_threshold = {}
        for tau in THRESHOLDS:
            J = [j for j in cells if tau is None or pt[j]["gross"] >= tau]
            label = "all_configurations" if tau is None else f"{tau:.2f}"
            if not J:
                by_threshold[label] = {"n_judges": 0}
                continue
            gaps = [pt[j]["gap"] for j in J]
            by_threshold[label] = {
                "n_judges": len(J), "judges": J, "mean_gap": mean(gaps),
                "mean_gap_ci": ci(np.nanmean([boots[j] for j in J], axis=0)),
                "min_gap": float(np.nanmin(gaps)), "gap_positive": sum(g > 0 for g in gaps),
                "gap_ci_above_zero": sum(ci(boots[j])[0] > 0 for j in J),
                "selection": kept_of_means([selection[j] for j in J if j in selection]),
                # The headline's judge set (Figure 3's seven), so the row is comparable to it.
                "selection_core": kept_of_means([selection[j] for j in J
                                                 if j in selection and j in cjs.CORE])}
        win = {j: selection_arrays(r) for j, r in rows.items()}
        out[suite] = {"cells": {j: {**pt[j], "gap_ci": ci(boots[j])} for j in cells},
                      "by_threshold": by_threshold,
                      "split_half": split_half(cells, win, lambda k: k[0], universe, n_splits),
                      "scored_in": "November" if suite in SUITES else "July"}
    return out


# -------------------------------------------------------------- gzbz 5: estimators
def sec_estimators(n_boot):
    names = {"pooled_paper": "auroc", "pooled_each_success_once": "auroc_once",
             "instance_paired": "paired"}
    out = {}
    for suite in list(SUITES) + list(LONG):
        d = SUITES.get(suite) or LONG[suite]
        table = {}
        for j in judges_of(suite):
            rows = load(d, j)
            if not rows:
                continue
            c = Cell(rows)
            b = c.bind({k: i for i, k in enumerate(c.keys)})
            weights = boot_weights(len(c.keys), n_boot, 0)
            table[j] = {n: {**b.point(e), "gap_ci": ci(b.boots(weights, e))} for n, e in names.items()}
            table[j]["n_inst"] = len(c.keys)
        agreement = {}
        js = list(table)
        for n in ("pooled_each_success_once", "instance_paired"):
            per = {}
            for band in ("near", "gross", "gap"):
                a = [table[j]["pooled_paper"][band] for j in js]
                z = [table[j][n][band] for j in js]
                ra_, rz = sps.rankdata(a), sps.rankdata(z)
                per[band] = {"spearman_with_paper": float(sps.spearmanr(a, z)[0]),
                             "largest_rank_move": float(np.abs(ra_ - rz).max()),
                             "largest_value_change": float(np.abs(np.array(a) - np.array(z)).max())}
            per["same_best_near_judge"] = bool(
                max(js, key=lambda j: table[j]["pooled_paper"]["near"])
                == max(js, key=lambda j: table[j][n]["near"]))
            per["gap_sign_changes"] = [j for j in js if (table[j]["pooled_paper"]["gap"] > 0)
                                       != (table[j][n]["gap"] > 0)]
            per["gap_significance_changes"] = [
                j for j in js if (table[j]["pooled_paper"]["gap_ci"][0] > 0) != (table[j][n]["gap_ci"][0] > 0)]
            agreement[n] = per
        out[suite] = {"judges": table, "agreement": agreement}
    return out


# ------------------------------------------------------------------ gzbz 6a: repair
@functools.lru_cache(maxsize=None)
def pool_replays(pool):
    return fl.load_replays(ROOT / "results" / "final_labels", [pool])


def relabel_repair(rows, pool):
    """A fine-tuning score file under LABELS, relabelled as final_labels.py relabels the pools.

    These files score the pools' current rollouts, which were all replayed (libero_10_r2 as regenerated on
    2026-11-07), so every row has a replay. The judges were still trained on the stored labels.
    """
    if not LABELS:
        return rows
    label, rebase = fl.VARIANTS[LABELS]
    suite = pool.removesuffix("_ext")
    new, _ = fl.relabel(rows, pool_replays(pool), label, fl.OFFSET_RULE.get(suite), rebase)
    return new


def repair_rows(kind, cond, tag, directory, tasks=None, suite=None):
    name = f"scores_{kind}_{cond}" + (f"_{tag}" if tag else "") + f"__{directory}.json"
    p = ROOT / "results" / "repair_v2" / name
    if not p.exists():
        return None
    rows = relabel_repair(json.loads(p.read_text()), directory)
    return [{**r, "suite": suite or directory} for r in rows if tasks is None or r["task_id"] in tasks]


def gather(kind, cond, tag, plan):
    """Rows of several (directory, tasks, suite) entries; None if any file is missing."""
    out = []
    for directory, tasks, suite in plan:
        rows = repair_rows(kind, cond, tag, directory, tasks, suite)
        if rows is None:
            return None
        out += rows
    return out


def sec_repair(n_boot):
    july = json.loads((ROOT / "results" / "repair_analysis.json").read_text())
    out = {"july_seed0": {c: {"held_out_delta_near": july[c]["held_out"]["delta_near"],
                              "held_out_delta_gross": july[c]["held_out"]["delta_gross"],
                              "transfer_delta_near": july[c]["transfer"]["delta_near"],
                              "transfer_delta_gross": july[c]["transfer"]["delta_gross"]}
                          for c in july},
           "note": ("July's seed 0 is not a rerun target: the long-horizon rollouts were regenerated "
                    "(27 label flips among 900 shared ids) and the same seed under newer peft gives a "
                    "different model. paired_deltas' n_instances counts instances with a success, "
                    "including some with no failure in either band.")}
    for split, spec in REPAIR_SPLITS.items():
        held = [(d, tasks, suite) for suite, tasks in spec["held_out"].items()
                for d in [suite] + spec["extra_dirs"].get(suite, [])]
        transfer = spec["transfer"]
        plans = {"held_out": held, "transfer": [(transfer, None, transfer)],
                 "transfer_with_added_rollouts": [(transfer, None, transfer),
                                                  (f"{transfer}_ext", None, transfer)]}
        out[split] = {}
        for cond in ("binary", "calibrated"):
            seeds = {}
            for seed in (0, 1, 2):
                tag = f"{split}_s{seed}"
                rng = np.random.default_rng(seed)
                one = {}
                for name, plan in plans.items():
                    t, b = gather("tuned", cond, tag, plan), gather("base", cond, None, plan)
                    if t is None or b is None:
                        one[name] = None
                        continue
                    one[name] = ra.paired_deltas(t, b, n_boot, rng)
                    if name == "held_out":
                        one["near_selection"] = {"tuned": ra.near_selection(t)[0],
                                                 "base": ra.near_selection(b)[0],
                                                 "random": 1 / 3, "n_instances": ra.near_selection(t)[1]}
                manifest = ROOT / "checkpoints" / f"judge_lora_{cond}_{tag}" / "train_manifest.json"
                if manifest.exists():
                    one["n_train_samples"] = json.loads(manifest.read_text())["n_samples"]
                seeds[seed] = one
            summary = {}
            for name in plans:
                got = [s[name] for s in seeds.values() if s.get(name)]
                if not got:
                    continue
                for stat in ("delta_near", "delta_gross", "dissociation"):
                    vals = [g[stat] for g in got]
                    summary[f"{name}.{stat}"] = {
                        "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else NAN,
                        "min": float(min(vals)), "max": float(max(vals)), "seeds": len(vals)}
                summary[f"{name}.seeds_delta_near_ci_above_zero"] = sum(g["delta_near_ci"][0] > 0 for g in got)
            out[split][cond] = {"seeds": seeds, "summary": summary}
    return out


# -------------------------------------------------------------- gzbz 6b: policy pools
def policy_win(scores, ok, triples):
    """P(the judge's pick succeeds) per triple, ties split evenly."""
    v = scores[triples]
    tied = v == v.max(axis=1, keepdims=True)
    return (tied & ok[triples]).sum(axis=1) / tied.sum(axis=1)


def pool_classes(ok, band, triples):
    """Each triple's success count, and which pool classes it belongs to.

    "easy": every failure in the pool is gross. "hard": every failure is near.
    "any_near": at least one near failure and none outside the two bands.
    """
    n_s = ok[triples].sum(axis=1)
    b = band[triples]
    n_fail, n_near = (b != "S").sum(1), (b == "near").sum(1)
    n_gross, n_other = (b == "gross").sum(1), (b == "other").sum(1)
    mixed = (n_s >= 1) & (n_s <= 2)
    return n_s, {"easy": mixed & (n_gross == n_fail), "hard": mixed & (n_near == n_fail),
                 "any_near": mixed & (n_near >= 1) & (n_other == 0)}


def within_strata_contrast(cells, strata, cls):
    """Gain over random on easy pools and on `cls` pools, compared within (task, success count).

    `cells` maps (task, class, n) to (wins, pools) under one set of weights, `strata`
    maps (task, n) to its fixed weight. A stratum empty on either side in this
    replicate is left out of both, so the contrast stays within strata.
    """
    te = tc = tw = 0.0
    for (t, n), w in strata.items():
        ew, ep = cells[(t, "easy", n)]
        cw, cp = cells[(t, cls, n)]
        if ep > 0 and cp > 0:
            te += w * (ew / ep - n / 3)
            tc += w * (cw / cp - n / 3)
            tw += w
    return (te / tw, tc / tw) if tw else (NAN, NAN)


def stratum_weights(cells, cls, ns=(1, 2)):
    """Fixed weights: the harmonic-style n_e n_c / (n_e + n_c) of each stratum with both classes."""
    out = {}
    for t, c, n in cells:
        if c == cls and n in ns:
            ne, nc = cells[(t, "easy", n)][1], cells[(t, cls, n)][1]
            if ne > 0 and nc > 0:
                out[(t, n)] = ne * nc / (ne + nc)
    return out


def sec_policy(n_boot):
    dirs = ["results/natural_10", "results/natural_10_r2"]
    judges = [p.stem.removeprefix("scores_") for p in sorted((ROOT / dirs[0]).glob("scores_*.json"))]
    per_judge = {j: collections.defaultdict(dict) for j in judges}
    for d in dirs:
        for j in judges:
            for r in json.loads((ROOT / d / f"scores_{j}.json").read_text()):
                per_judge[j][r["task_id"]][r["traj_id"]] = r
    tasks = {}  # task -> meta for its rollouts, in a fixed order
    for t, rows in per_judge[judges[0]].items():
        ids = sorted(rows)
        ok = np.array([rows[i]["success"] for i in ids], bool)
        band = np.array([("S" if rows[i]["success"] else (na.natural_band(rows[i]) or "other")) for i in ids])
        triples = np.array(list(itertools.combinations(range(len(ids)), 3)))
        n_s, masks = pool_classes(ok, band, triples)
        tasks[t] = {"ids": ids, "ok": ok, "band": band, "triples": triples, "n_s": n_s,
                    "idx": {(c, n): np.nonzero(masks[c] & (n_s == n))[0] for c in masks for n in (1, 2)}}
    out = {"n_rollouts": sum(len(m["ids"]) for m in tasks.values()),
           "n_success": int(sum(m["ok"].sum() for m in tasks.values())),
           "n_near": int(sum((m["band"] == "near").sum() for m in tasks.values())),
           "n_gross": int(sum((m["band"] == "gross").sum() for m in tasks.values())),
           "n_other_failures": int(sum((m["band"] == "other").sum() for m in tasks.values())),
           "near_failures_by_task": {str(t): int((m["band"] == "near").sum()) for t, m in tasks.items()}}
    # Some judges have no score for some rollouts (goal-image encoders need a goal
    # frame); a pool counts for a judge only if the judge scored all three.
    win, valid = {j: {} for j in judges}, {j: {} for j in judges}
    for j in judges:
        for t, m in tasks.items():
            sc = np.array([per_judge[j][t].get(i, {}).get("score", NAN) for i in m["ids"]], float)
            have = np.isfinite(sc)[m["triples"]].all(axis=1)
            w = np.zeros(len(m["triples"]))
            w[have] = policy_win(sc, m["ok"], m["triples"][have])
            win[j][t], valid[j][t] = w, have.astype(float)

    def evaluate(j, weights):
        """(task, class, n) -> (wins, pools), and overall accuracy, under triple weights."""
        cells = {}
        acc = base = oracle = tot = 0.0
        for t, m in tasks.items():
            wj = weights[t] * valid[j][t]
            acc += (win[j][t] * wj).sum()
            base += (m["n_s"] / 3 * wj).sum()
            oracle += ((m["n_s"] > 0) * wj).sum()
            tot += wj.sum()
            for (c, n), ix in m["idx"].items():
                ww = wj[ix]
                cells[(t, c, n)] = (float((win[j][t][ix] * ww).sum()), float(ww.sum()))
        return cells, {"accuracy": acc / tot, "random": base / tot, "oracle": oracle / tot}

    def composition_only(cells, cls, pi):
        """The contrast with success count held fixed but not task, kept for comparison."""
        vals = {}
        for c in ("easy", cls):
            g = 0.0
            for n, w in pi.items():
                wins = sum(v[0] for k, v in cells.items() if k[1] == c and k[2] == n)
                pools = sum(v[1] for k, v in cells.items() if k[1] == c and k[2] == n)
                g += w * (wins / pools - n / 3) if pools else NAN
            vals[c] = g
        return vals["easy"], vals[cls]

    unit = {t: np.ones(len(m["triples"])) for t, m in tasks.items()}
    point = {j: evaluate(j, unit) for j in judges}
    views = {"all": ("hard", (1, 2)), "one_success": ("hard", (1,)), "two_successes": ("hard", (2,)),
             "any_near": ("any_near", (1, 2))}
    strata = {j: {v: stratum_weights(point[j][0], c, ns) for v, (c, ns) in views.items()} for j in judges}
    c0 = point[judges[0]][0]
    mix = {n: sum(c0[(t, cl, n)][1] for t in tasks for cl in ("easy", "hard")) for n in (1, 2)}
    pi = {n: mix[n] / sum(mix.values()) for n in (1, 2)}
    out["pool_counts"] = {c: {n: sum(c0[(t, c, n)][1] for t in tasks) for n in (1, 2)}
                          for c in ("easy", "hard", "any_near")}
    out["tasks_contributing"] = {v: sorted({t for t, _ in strata[judges[0]][v]}) for v in views}

    rng = np.random.default_rng(0)
    boots = {j: {v: [] for v in views} for j in judges}
    boots_comp = {j: [] for j in judges}
    boots_gain = {j: [] for j in judges}
    for _ in range(n_boot):
        weights = {}
        for t, m in tasks.items():
            c = rng.multinomial(len(m["ids"]), np.full(len(m["ids"]), 1 / len(m["ids"]))).astype(float)
            weights[t] = c[m["triples"][:, 0]] * c[m["triples"][:, 1]] * c[m["triples"][:, 2]]
        for j in judges:
            cells, overall = evaluate(j, weights)
            boots_gain[j].append(overall["accuracy"] - overall["random"])
            for v, (cls, _) in views.items():
                boots[j][v].append(within_strata_contrast(cells, strata[j][v], cls))
            boots_comp[j].append(composition_only(cells, "hard", pi))

    judge_out = {}
    for j in judges:
        rows = [r for t in tasks for r in per_judge[j][t].values()]
        band = {r["traj_id"]: ("S" if r["success"] else na.natural_band(r)) for r in rows}
        pos = [r["score"] for r in rows if band[r["traj_id"]] == "S"]
        auc = {b: metrics.auroc(pos, [r["score"] for r in rows if band[r["traj_id"]] == b])
               for b in ("near", "gross")}
        cells, overall = point[j]
        res_j = {"n_rollouts_scored": len(rows), "near_auroc": auc["near"], "gross_auroc": auc["gross"],
                 "functional": bool(auc["gross"] >= FUNCTIONAL_MIN),
                 "all_pools": {**overall, "gain_ci": ci(boots_gain[j])}}
        for v, (cls, _) in views.items():
            e, h = within_strata_contrast(cells, strata[j][v], cls)
            arr = np.array(boots[j][v], float)
            res_j[v] = {"gain_easy": e, "gain_near": h, "drop": h - e, "n_strata": len(strata[j][v]),
                        "gain_easy_ci": ci(arr[:, 0]), "gain_near_ci": ci(arr[:, 1]),
                        "drop_ci": ci(arr[:, 1] - arr[:, 0])}
        e, h = composition_only(cells, "hard", pi)
        arr = np.array(boots_comp[j], float)
        res_j["success_count_only_not_task"] = {"gain_easy": e, "gain_near": h, "drop": h - e,
                                                "drop_ci": ci(arr[:, 1] - arr[:, 0])}
        judge_out[j] = res_j
    fn = [j for j in judges if judge_out[j]["functional"]]
    summary = {}
    for v in views:
        me = mean([judge_out[j][v]["gain_easy"] for j in fn])
        mh = mean([judge_out[j][v]["gain_near"] for j in fn])
        be = np.nanmean([np.array(boots[j][v], float)[:, 0] for j in fn], axis=0)
        bh = np.nanmean([np.array(boots[j][v], float)[:, 1] for j in fn], axis=0)
        use = be > 0
        summary[v] = {"gain_easy": me, "gain_easy_ci": ci(be), "gain_near": mh, "gain_near_ci": ci(bh),
                      "drop": mh - me, "drop_ci": ci(bh - be), "kept": mh / me if me > 0 else NAN,
                      "erased": 1 - mh / me if me > 0 else NAN, "kept_ci": ci(bh[use] / be[use]),
                      "judges_with_drop_ci_below_zero": sum(judge_out[j][v]["drop_ci"][1] < 0 for j in fn)}
    out["judges"] = judge_out
    out["functional_judges"] = fn
    out["mean_over_functional"] = summary
    out["mean_gain_all_pools"] = mean([judge_out[j]["all_pools"]["accuracy"] - judge_out[j]["all_pools"]["random"]
                                       for j in fn])
    out["limits"] = ("One rollout per start state, so pools mix start states within a task. Tasks with "
                     "no near failures cannot enter the contrast.")
    return out


# ---------------------------------------------------------------- gzbz 2b / CQ6y 2
def identical_rollouts(a_rows, b_rows, tol_m=0.001):
    """Rows of two pools restricted to rollouts that really are the same.

    The camera variants replay the same commands but the replays are not
    bit-identical: some rollouts land elsewhere or change label. Same traj_id, same
    label, and object-to-goal distance within `tol_m` where measured.
    """
    b_by = {r["traj_id"]: r for r in b_rows}
    keep = set()
    for r in a_rows:
        o = b_by.get(r["traj_id"])
        if o is None or o["condition"] != r["condition"]:
            continue
        x, y = r.get("target_offset_m"), o.get("target_offset_m")
        if (x is None) != (y is None) or (x is not None and abs(x - y) > tol_m):
            continue
        keep.add(r["traj_id"])
    return ([r for r in a_rows if r["traj_id"] in keep], [r for r in b_rows if r["traj_id"] in keep],
            len(keep), len({r["traj_id"] for r in a_rows} & set(b_by)))


def sec_variants(n_boot):
    out = {"note": ("cam512 and wrist replay the same commands; encoder goal images come from a "
                    "different pool in each, so encoder deltas are not camera-only.")}
    for v in VARIANTS:
        out[v] = {}
        for suite, d in SUITES.items():
            vdir = f"results/{v}_{suite.removeprefix('libero_')}"
            if LABELS:
                # Variant and baseline under the same labels (final_labels.py relabels both).
                vdir = f"results/relabeled/{LABELS}_{v}/{suite.removeprefix('libero_')}"
            if not (ROOT / vdir).exists():
                out[v][suite] = None
                continue
            cells, sel_v, sel_b = {}, {}, {}
            for j in ex.FIGURE:
                rows, base = load(vdir, j), load(d, j)
                if not rows or not base:
                    continue
                ca = Cell(rows)
                cb = Cell(restrict(base, ca.keys))
                shared = sorted(set(ca.keys) & set(cb.keys))
                if len(shared) < 5:
                    continue
                index = {k: i for i, k in enumerate(shared)}
                ba, bb = ca.bind(index), cb.bind(index)
                weights = boot_weights(len(shared), n_boot, 0)
                ga, gb = ba.boots(weights), bb.boots(weights)
                dn = np.array([ba.near.auroc(w) - bb.near.auroc(w) for w in weights])
                pa, pb = ba.point(), bb.point()
                extra = {}
                if v in ("cam512", "wrist"):
                    ia, ib, n_same, n_shared = identical_rollouts(restrict(rows, shared), restrict(base, shared))
                    ca2, cb2 = Cell(ia), Cell(ib)
                    both_keys = sorted(set(ca2.keys) & set(cb2.keys))
                    if len(both_keys) >= 5:
                        idx2 = {k: i for i, k in enumerate(both_keys)}
                        b2a, b2b = ca2.bind(idx2), cb2.bind(idx2)
                        w2 = boot_weights(len(both_keys), n_boot, 0)
                        p2a, p2b = b2a.point(), b2b.point()
                        extra = {"identical_rollouts": {
                            "n_rollouts": n_same, "n_shared": n_shared, "n_inst": len(both_keys),
                            "delta_near": p2a["near"] - p2b["near"],
                            "delta_near_ci": ci([b2a.near.auroc(w) - b2b.near.auroc(w) for w in w2]),
                            "delta_gap": p2a["gap"] - p2b["gap"],
                            "delta_gap_ci": ci(b2a.boots(w2) - b2b.boots(w2)),
                            "variant": p2a, "baseline": p2b}}
                cells[j] = {**extra, "n_inst": len(shared), "n_near": ba.near.n, "n_gross": ba.gross.n,
                            "variant": {**pa, "gap_ci": ci(ga)}, "baseline": {**pb, "gap_ci": ci(gb)},
                            "delta_near": pa["near"] - pb["near"], "delta_near_ci": ci(dn),
                            "delta_gap": pa["gap"] - pb["gap"], "delta_gap_ci": ci(ga - gb),
                            "functional": bool(pa["gross"] >= FUNCTIONAL_MIN),
                            "functional_baseline": bool(pb["gross"] >= FUNCTIONAL_MIN)}
                keep = set(shared)
                for store, src in ((sel_v, rows), (sel_b, base)):
                    s = sr.paired_drop(restrict(src, keep), n_boot=1)
                    if "easy_acc" in s:
                        store[j] = (s["easy_acc"], s["hard_acc"])
            fn = [j for j, c in cells.items() if c["functional"]]
            # Comparisons with the baseline use judges passing the screen on both, so that
            # neither column carries a judge the other excludes.
            both = [j for j in fn if cells[j]["functional_baseline"]]
            core = [j for j in both if j in cjs.CORE]
            same = [cells[j]["identical_rollouts"] for j in both if "identical_rollouts" in cells[j]]
            out[v][suite] = {
                "judges": cells, "functional": fn, "functional_on_both": both,
                "n_functional": len(fn), "n_functional_on_both": len(both),
                "gap_positive": sum(cells[j]["variant"]["gap"] > 0 for j in fn),
                "gap_ci_above_zero": sum(cells[j]["variant"]["gap_ci"][0] > 0 for j in fn),
                "mean_gap_all_functional": mean([cells[j]["variant"]["gap"] for j in fn]),
                "mean_gap": mean([cells[j]["variant"]["gap"] for j in both]),
                "mean_gap_baseline": mean([cells[j]["baseline"]["gap"] for j in both]),
                "mean_near": mean([cells[j]["variant"]["near"] for j in both]),
                "mean_near_baseline": mean([cells[j]["baseline"]["near"] for j in both]),
                "mean_gross": mean([cells[j]["variant"]["gross"] for j in both]),
                "mean_gross_baseline": mean([cells[j]["baseline"]["gross"] for j in both]),
                "selection": kept_of_means([sel_v[j] for j in both if j in sel_v]),
                "selection_baseline": kept_of_means([sel_b[j] for j in both if j in sel_b]),
                "selection_core": kept_of_means([sel_v[j] for j in core if j in sel_v]),
                "selection_core_baseline": kept_of_means([sel_b[j] for j in core if j in sel_b]),
                "identical_rollouts": {
                    "mean_delta_near": mean([c["delta_near"] for c in same]),
                    "mean_delta_gap": mean([c["delta_gap"] for c in same]),
                    "share_identical": mean([c["n_rollouts"] / c["n_shared"] for c in same])} if same else None}
    return out


# ---------------------------------------------------------------- CQ6y 1: tolerance
def paired_penalty_ci(rows_a, rows_b, n_boot, seed=0):
    """Interval on the change in mean P_ok penalty, resampling instances for both prompts."""
    def table(rows):
        S = {key(r): r["score"] for r in rows if r["condition"] == "S"}
        t = collections.defaultdict(list)
        for r in rows:
            if r["condition"] == "P_ok" and key(r) in S:
                t[key(r)].append(S[key(r)] - r["score"])
        return t
    ta, tb = table(rows_a), table(rows_b)
    keys = sorted(set(ta) & set(tb))
    if len(keys) < 2:
        return [NAN, NAN]
    sa, sb = (np.array([sum(t[k]) for k in keys]) for t in (ta, tb))
    na_, nb_ = (np.array([len(t[k]) for k in keys], float) for t in (ta, tb))
    weights = boot_weights(len(keys), n_boot, seed)
    return ci((weights * sa).sum(1) / (weights * na_).sum(1) - (weights * sb).sum(1) / (weights * nb_).sum(1))


def tol_rows(run, suite, tol):
    """One judge's tolerance-prompt rows on a suite (original and added pools), under LABELS like the pools."""
    short, rows = suite.removeprefix("libero_"), []
    for pool, sfx in ((suite, ""), (f"{suite}_ext", "_ext")):
        if tol in TOL_API_FILE:
            p = ROOT / TOL_API_DIR / f"scores_{TOL_API_FILE[tol]}__{pool}.json"
            part = clean(json.loads(p.read_text())) if run == "corrected" and p.exists() else None
        else:
            part = load(TOL_RUNS[run].format(short=short) + sfx, tol)
        if part:
            rows += relabel_repair(part, pool)
    return rows


def sec_tolerance(n_boot):
    return {run: tolerance_run(run, n_boot) for run in TOL_RUNS}


def tolerance_run(run, n_boot):
    out = {}
    for suite, d in SUITES.items():
        out[suite] = {}
        for tol, base in TOLERANCE_PAIRS.items():
            rt = tol_rows(run, suite, tol)
            if not rt:
                continue
            ids = {r["traj_id"] for r in rt}
            rb = [r for r in load(d, base) if r["traj_id"] in ids]
            cell = {"n_rollouts": len(rt), "tasks": sorted({r["task_id"] for r in rt})}
            for name, rows in (("baseline", rb), ("tolerance", rt)):
                m = h3.rung_metrics(rows)
                r = res.resolution(rows, n_boot, ex.RES_SEED)
                p = [p for p in r["curves"]["P_ok"] if p["x"] == 0.75]
                S = {key(x): x for x in rows if x["condition"] == "S"}
                pert = [x for x in rows if x["condition"] in ("F", "P_ok") and key(x) in S]
                cell[name] = {"near": m["near_auroc"], "gross": m["gross_auroc"],
                              "p_ok_075": p[0] if p else None,
                              "penalty": list(h2c.control_effect(S, pert, n_boot=n_boot))}
            cell["delta_near"] = cell["tolerance"]["near"] - cell["baseline"]["near"]
            cell["delta_gross"] = cell["tolerance"]["gross"] - cell["baseline"]["gross"]
            cell["functional_baseline"] = bool(cell["baseline"]["gross"] >= FUNCTIONAL_MIN)
            ct, cb = Cell(rt), Cell(rb)
            keys = sorted(set(ct.keys) & set(cb.keys))
            index = {k: i for i, k in enumerate(keys)}
            bt, bb = ct.bind(index), cb.bind(index)
            weights = boot_weights(len(keys), n_boot, 0)
            cell["delta_near_ci"] = ci([bt.near.auroc(w) - bb.near.auroc(w) for w in weights])
            cell["delta_gross_ci"] = ci([bt.gross.auroc(w) - bb.gross.auroc(w) for w in weights])
            cell["delta_gap_ci"] = ci(bt.boots(weights) - bb.boots(weights))
            cell["delta_penalty"] = cell["tolerance"]["penalty"][0] - cell["baseline"]["penalty"][0]
            cell["delta_penalty_ci"] = paired_penalty_ci(rt, rb, n_boot)
            if cell["tolerance"]["p_ok_075"] and cell["baseline"]["p_ok_075"]:
                cell["delta_p_ok_075"] = cell["tolerance"]["p_ok_075"]["auroc"] - cell["baseline"]["p_ok_075"]["auroc"]
            out[suite][base] = cell
    return out


# ----------------------------------------------------------------- CQ6y 2,3: percept
def quantiles(xs):
    xs = [x for x in xs if x is not None]
    return ({"median": float(np.median(xs)), "p25": float(np.percentile(xs, 25)),
             "p75": float(np.percentile(xs, 75)), "n": len(xs)} if xs else None)


def sec_percept(_n_boot):
    path = ROOT / "results" / "perceptibility.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    rows = data["rows"]
    out = {"changed_levels": data["changed_levels"], "by_multiple": {}, "boundary_crossing": {}, "tasks": {}}
    for suite in SUITES:
        rs = [r for r in rows if r["suite"] == suite]
        table = {}
        for m in sorted({r["multiple"] for r in rs if r["multiple"] is not None}):
            sel = [r for r in rs if r["multiple"] == m]
            table[f"{m:g}"] = {k: quantiles([r.get(k) for r in sel])
                               for k in ("shift_cm", "shift_px", "obj_shift_cm", "obj_shift_px",
                                         "mean_abs_diff", "changed_frac")}
            table[f"{m:g}"]["share_failed"] = float(np.mean([r["condition"] == "F" for r in sel]))
        out["by_multiple"][suite] = table
        scale = [r["shift_px"] / r["px_body_cm"] for r in rs if r["px_body_cm"] > 1]
        crossing = [r for r in rs if r.get("from_ok75_px") is not None]
        crossing_obj = [r for r in crossing if r.get("from_ok75_obj_px") is not None]
        out["boundary_crossing"][suite] = {
            "px_per_cm": quantiles(scale),
            "from_ok75_px": quantiles([r["from_ok75_px"] for r in crossing]),
            "from_ok75_cm": quantiles([r["from_ok75_cm"] for r in crossing]),
            "share_under_2px": float(np.mean([r["from_ok75_px"] < 2 for r in crossing])) if crossing else NAN,
            "share_under_5px": float(np.mean([r["from_ok75_px"] < 5 for r in crossing])) if crossing else NAN,
            # The task's own object: what a judge reading the task would look at.
            "n_tasks_with_object": len({r["task_id"] for r in crossing_obj}),
            "from_ok75_obj_px": quantiles([r["from_ok75_obj_px"] for r in crossing_obj]),
            "from_ok75_obj_cm": quantiles([r["from_ok75_obj_cm"] for r in crossing_obj]),
            "obj_share_under_2px": float(np.mean([r["from_ok75_obj_px"] < 2 for r in crossing_obj])) if crossing_obj else NAN,
            "obj_share_under_5px": float(np.mean([r["from_ok75_obj_px"] < 5 for r in crossing_obj])) if crossing_obj else NAN}
    # Task level: is a task's near-miss difficulty tied to how much its near-misses show?
    points = []
    for suite, d in SUITES.items():
        rows_by_j = {j: load(d, j) for j in cjs.CORE}
        fn = [j for j, r in rows_by_j.items() if r and h3.rung_metrics(r)["gross_auroc"] >= FUNCTIONAL_MIN]
        for t in sorted({r["task_id"] for r in rows_by_j[cjs.CORE[0]]}):
            near = []
            for j in fn:
                sub = [r for r in rows_by_j[j] if r["task_id"] == t]
                m = h3.rung_metrics(sub)
                if m["n_near"] >= 8:  # task_variance.MIN_NEAR
                    near.append(m["near_auroc"])
            px = [r for r in rows if r["suite"] == suite and r["task_id"] == t]
            nb = [r for r in px if r["condition"] == "F" and r["multiple"] is not None
                  and r["multiple"] <= NEAR_MAX_MULT]
            if not near or not nb:
                continue
            at1 = [r["shift_px"] for r in px if r["multiple"] == 1.0]
            points.append({"suite": suite, "task_id": int(t), "near_auroc_mean": mean(near),
                           "near_shift_px": float(np.median([r["shift_px"] for r in nb])),
                           "near_obj_px": float(np.median([r["obj_shift_px"] for r in nb
                                                           if r.get("obj_shift_px") is not None] or [NAN])),
                           "near_shift_cm": float(np.median([r["shift_cm"] for r in nb])),
                           "near_mean_abs_diff": float(np.median([r["mean_abs_diff"] for r in nb])),
                           "near_changed_frac": float(np.median([r["changed_frac"] for r in nb])),
                           "boundary_shift_px": float(np.median(at1)) if at1 else NAN,
                           "from_ok75_px": float(np.median([r["from_ok75_px"] for r in nb
                                                            if r.get("from_ok75_px") is not None] or [NAN]))})
    out["tasks"] = points
    out["task_spread_at_boundary_px"] = quantiles([p["boundary_shift_px"] for p in points
                                                   if p["boundary_shift_px"] == p["boundary_shift_px"]])
    if points:
        out["task_spread_at_boundary_px"]["min"] = float(np.nanmin([p["boundary_shift_px"] for p in points]))
        out["task_spread_at_boundary_px"]["max"] = float(np.nanmax([p["boundary_shift_px"] for p in points]))
    corr = {}
    for feat in ("near_shift_px", "near_obj_px", "near_mean_abs_diff", "from_ok75_px"):
        for scope in list(SUITES) + ["ALL"]:
            sel = [p for p in points if (scope == "ALL" or p["suite"] == scope) and p[feat] == p[feat]]
            if len(sel) >= 5:
                r, pv = sps.spearmanr([p[feat] for p in sel], [p["near_auroc_mean"] for p in sel])
                corr[f"{feat}|{scope}"] = {"rho": float(r), "p": float(pv), "n": len(sel)}
    for k, v in holm({k: v["p"] for k, v in corr.items()}).items():
        corr[k]["p_holm"] = v
    # Exploratory, post hoc. "ALL" mixes suites whose functional judge sets differ.
    out["difficulty_correlations_exploratory"] = corr
    return out


# ------------------------------------------------- CQ6y 2, gzbz 2: equal visible change
# How much a rollout's image changed, and how far its objects moved, against its own success.
# shift_px, the largest move of any body, can be a fixture that the reset moved; obj_shift_px
# is the task's own object but exists only for tasks with a placement target.
VIS_BINS = {"obj_shift_px": (0, 5, 10, 20, 40, np.inf), "shift_px": (0, 5, 10, 20, 40, np.inf),
            "mean_abs_diff": (0, 7, 10, 13, 16, 20, np.inf)}
# The same-bin gap moves with where the edges fall, so it is quoted as a range over these.
VIS_ALT_BINS = {"obj_shift_px": {"coarse": (0, 10, 20, 40, np.inf), "coarser": (0, 15, 40, np.inf),
                                 "shifted": (0, 7, 14, 28, 56, np.inf), "half_octave": (0, 5, 7, 10, 14, 20, 28, 40, 56, np.inf)},
                "mean_abs_diff": {"coarse": (0, 10, 15, 20, np.inf), "shifted": (0, 8, 11, 14, 17, 21, np.inf)}}
FAR_NEAR_CM = 10.0  # a near-band failure whose objects moved this far is not near in state


def visible_strata(rows, px, metric, edges=None):
    """A judge's rows split by (task, bin of visible change); every stratum keeps the task's successes."""
    edges = VIS_BINS[metric] if edges is None else edges
    strata = collections.defaultdict(list)
    success = collections.defaultdict(list)
    for r in rows:
        if r["condition"] == "S":
            success[r["task_id"]].append(r)
        elif r["condition"] == "F" and r.get("boundary_multiple") is not None:
            q = px.get((r["task_id"], r["demo"], r["traj_id"]), {}).get(metric)
            if q is not None:
                strata[(r["task_id"], int(np.digitize(q, edges)) - 1)].append(r)
    return {k: success[k[0]] + v for k, v in strata.items()}


def matched_gap(cells_by_judge, index, n_boot, min_each=3):
    """Near/gross gap within (task, bin), pooled with weights n_near*n_gross/(n_near+n_gross).

    Failures are compared only with failures of the same task whose image changed by
    a similar amount, so what is left cannot be put down to one band simply changing
    the image more. Returns the mean over judges and an instance-bootstrap interval.
    """
    weights = boot_weights(len(index), n_boot, 0)
    points, boots, n_strata, used_near, used_gross = [], [], [], [], []
    for strata in cells_by_judge.values():
        terms = []
        for rows in strata.values():
            b = Cell(rows).bind(index)
            if b.near.n >= min_each and b.gross.n >= min_each:
                terms.append((b, b.near.n * b.gross.n / (b.near.n + b.gross.n)))
        if not terms:
            continue
        total = sum(w for _, w in terms)
        points.append(sum(w * b.point()["gap"] for b, w in terms) / total)
        # A resample can empty a band of a small stratum. That replicate's mean is then over
        # the strata it still has: letting one stratum's NaN void the replicate would keep
        # only the resamples that happen to fill every stratum, and bias the interval.
        g = np.stack([b.boots(weights) for b, _ in terms])
        w = np.array([w for _, w in terms])[:, None]
        have = ~np.isnan(g)
        boots.append((np.where(have, g, 0.0) * w).sum(axis=0) / np.maximum((have * w).sum(axis=0), 1e-12))
        n_strata.append(len(terms))
        used_near.append(sum(b.near.n for b, _ in terms))
        used_gross.append(sum(b.gross.n for b, _ in terms))
    if not points:
        return None
    return {"mean_gap": mean(points), "ci": ci(np.mean(boots, axis=0)), "n_judges": len(points),
            "n_strata": int(np.median(n_strata)), "n_near_used": int(np.median(used_near)),
            "n_gross_used": int(np.median(used_gross))}


def sec_visibility(n_boot):
    path = ROOT / "results" / "perceptibility.json"
    if not path.exists():
        return None
    rows_px = json.loads(path.read_text())["rows"]
    out = {}
    for suite, d in SUITES.items():
        px = {(r["task_id"], r["demo"], r["traj_id"]): r for r in rows_px if r["suite"] == suite}
        full = {j: load(d, j) for j in cjs.CORE + API}
        judges = {j: r for j, r in full.items()
                  if r and h3.rung_metrics(r)["gross_auroc"] >= FUNCTIONAL_MIN}
        keys = sorted({key(r) for rows in judges.values() for r in rows})
        index = {k: i for i, k in enumerate(keys)}
        cell = {j: Cell(r).bind(index) for j, r in judges.items()}
        weights = boot_weights(len(keys), n_boot, 0)
        raw = {"mean_gap": mean([c.point()["gap"] for c in cell.values()]),
               "ci": ci(np.mean([c.boots(weights) for c in cell.values()], axis=0)),
               "n_judges": len(cell)}
        by_metric = {}
        for metric, edges in VIS_BINS.items():
            table = []
            for i in range(len(edges) - 1):
                near, gross, n_near, n_gross = [], [], 0, 0
                for rows in judges.values():
                    keep = [r for r in rows if r["condition"] == "S" or (
                        r["condition"] == "F" and r.get("boundary_multiple") is not None
                        and px.get((r["task_id"], r["demo"], r["traj_id"]), {}).get(metric) is not None
                        and edges[i] <= px[(r["task_id"], r["demo"], r["traj_id"])][metric] < edges[i + 1])]
                    b = Cell(keep).bind(index)
                    p = np.ones(len(index))
                    if b.near.n:
                        near.append(b.near.auroc(p))
                    if b.gross.n:
                        gross.append(b.gross.auroc(p))
                    n_near, n_gross = b.near.n, b.gross.n
                table.append({"lo": float(edges[i]), "hi": float(edges[i + 1]), "n_near": n_near,
                              "n_gross": n_gross, "near": mean(near) if near else NAN,
                              "gross": mean(gross) if gross else NAN})
            strata = {j: visible_strata(r, px, metric) for j, r in judges.items()}
            by_metric[metric] = {"bins": table, "same_task_same_bin": matched_gap(strata, index, n_boot)}
            alt = {}
            for name, alt_edges in VIS_ALT_BINS.get(metric, {}).items():
                m = matched_gap({j: visible_strata(r, px, metric, alt_edges) for j, r in judges.items()},
                                index, n_boot)
                alt[name] = m
            by_metric[metric]["other_bin_edges"] = alt
            gaps = [m["mean_gap"] for m in alt.values() if m] + (
                [by_metric[metric]["same_task_same_bin"]["mean_gap"]] if by_metric[metric]["same_task_same_bin"] else [])
            by_metric[metric]["gap_range_over_bins"] = [float(min(gaps)), float(max(gaps))] if gaps else None
        # Near-band failures that are not near in state.
        ref = next(iter(judges.values()))
        nr = [r for r in ref if r["condition"] == "F" and r.get("boundary_multiple") is not None
              and r["boundary_multiple"] <= NEAR_MAX_MULT]
        moved = np.array([px[(r["task_id"], r["demo"], r["traj_id"])]["shift_cm"] for r in nr])
        goal = [r["target_offset_m"] * 100 for r in nr if r.get("target_offset_m") is not None]
        tasks = sorted({r["task_id"] for r in nr})
        share = {t: float(np.mean([m >= FAR_NEAR_CM for r, m in zip(nr, moved) if r["task_id"] == t]))
                 for t in tasks}

        def drop_far(rows):
            return [r for r in rows if not (
                r["condition"] == "F" and r.get("boundary_multiple") is not None
                and r["boundary_multiple"] <= NEAR_MAX_MULT
                and px[(r["task_id"], r["demo"], r["traj_id"])]["shift_cm"] >= FAR_NEAR_CM)]
        kept = [cell_summary(drop_far(r), n_boot) for r in judges.values()]
        kept = [c for c in kept if c]
        out[suite] = {
            "raw_gap": raw, "by_metric": by_metric,
            "near_band_state": {
                "n_near": len(nr), "object_to_goal_cm": quantiles(goal) if goal else None,
                "object_move_cm": quantiles(moved.tolist()),
                "share_moved_far": float(np.mean(moved >= FAR_NEAR_CM)), "far_cm": FAR_NEAR_CM,
                "share_moved_far_by_task": share},
            "gap_without_far_near": {
                "n_judges": len(kept), "n_near": int(np.median([c["n_near"] for c in kept])),
                "near": mean([c["near"] for c in kept]), "gross": mean([c["gross"] for c in kept]),
                "mean_gap": mean([c["gap"] for c in kept]),
                "gap_ci_above_zero": sum(c["gap_ci"][0] > 0 for c in kept)}}
    return out


def holm(pvals):
    """Holm-adjusted p-values for a family of tests."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (len(items) - i) * p))
        out[k] = running
    return out


# ------------------------------------------------------------------------ driver
def check_band_matches_paper():
    """Band must equal rung_metrics on real files, or nothing below can be trusted."""
    n = 0
    for suite in list(SUITES) + list(LONG):
        d = SUITES.get(suite) or LONG[suite]
        for j in judges_of(suite):
            rows = load(d, j)
            if not rows:
                continue
            m = h3.rung_metrics(rows)
            c = Cell(rows)
            p = c.bind({k: i for i, k in enumerate(c.keys)}).point()
            for ours, theirs in ((p["near"], m["near_auroc"]), (p["gross"], m["gross_auroc"])):
                assert (ours != ours and theirs != theirs) or np.isclose(ours, theirs), (d, j)
            n += 1
    return n


SECTIONS = {
    "sweep": lambda a: sec_sweep(a.n_boot), "state": lambda a: sec_state(a.n_boot),
    "bounds": lambda a: sec_bounds(a.n_boot), "screen": lambda a: sec_screen(a.n_boot, a.n_splits),
    "estimators": lambda a: sec_estimators(a.n_boot), "repair": lambda a: sec_repair(a.n_boot),
    "policy": lambda a: sec_policy(a.n_boot), "variants": lambda a: sec_variants(a.n_boot),
    "tolerance": lambda a: sec_tolerance(a.n_boot), "percept": lambda a: sec_percept(a.n_boot),
    "visibility": lambda a: sec_visibility(a.n_boot),
}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--sections", nargs="+", default=list(SECTIONS), choices=list(SECTIONS))
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--n-splits", type=int, default=200)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--variant", default=None,
                   help="read the pools relabelled by final_labels.py, results/relabeled/<variant>, "
                        "and write results/rebuttal_checks_<variant>.json")
    args = p.parse_args()
    if args.variant:
        global LABELS
        LABELS = args.variant
        for suite in SUITES:
            SUITES[suite] = f"results/relabeled/{args.variant}/{suite.removeprefix('libero_')}"
        # LIBERO-Long can be relabelled only on the 31 instances whose scored rollouts were replayed
        # (final_labels.py, LONG). The full pools stay on their stored labels; these two pairs compare
        # the stored and new labels on the same instances.
        for pool in ("libero_10", "libero_10_trunc"):
            for tag, name in (("stored", "submitted"), ("relabeled", args.variant)):
                d = f"results/relabeled/{name}_long/{pool}"
                if (ROOT / d).exists():
                    LONG[f"{pool}_31_{tag}"] = d
    if args.out is None:
        args.out = ROOT / "results" / f"rebuttal_checks_{args.variant}.json" if args.variant else OUT
    print(f"Band reproduces rung_metrics on {check_band_matches_paper()} score files", flush=True)
    for name in args.sections:
        result = SECTIONS[name](args)
        # Written after every section so that a late failure loses nothing.
        out = json.loads(args.out.read_text()) if args.out.exists() else {}
        out[name] = result
        out.setdefault("_meta", {})[name] = {"n_boot": args.n_boot, "n_splits": args.n_splits}
        args.out.write_text(json.dumps(out, indent=1, default=float))
        print(f"{name}: done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
