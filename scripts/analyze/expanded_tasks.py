#!/usr/bin/env python3
"""Do the single-stage results hold on every task of each suite? (rebuttal)

The submission scored 3 of LIBERO-Spatial's 10 tasks (20 demonstrations each),
5 of LIBERO-Object's (12 each) and all 10 of LIBERO-Goal (6 each). For the
rebuttal the missing tasks (Spatial 1, 3, 5-9; Object 5-9) and 6 further
demonstrations of every Goal task were generated with the same code and
settings. Every judge was then rescored in one rebuilt environment, the
submission's rollouts included, so the cohorts below differ only in which
rollouts they contain:

    original  the submission's rollouts, rescored   results/rescore_<suite>
    new       the rollouts added for the rebuttal   results/ladder_<suite>_ext
    pooled    both                                  results/pooled_<suite> (written here)

Every statistic comes from the paper's own estimators, imported rather than
reimplemented:

    near/gross AUROC, screen       h3_experiment.rung_metrics
    best-of-3 selection            selection_regime.paired_drop
    resolution r*, P_ok AUROC      nearmiss.resolution.resolution
    task-vs-judge decomposition    task_variance.build_grid / decompose

The one addition is an instance-cluster bootstrap interval on each judge's
gross-minus-near gap, which the paper reports only as a point estimate.

Output: results/expanded_tasks.json
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analyze"))
import core_judge_set as cjs  # noqa: E402
import h3_experiment as h3  # noqa: E402
import selection_regime as sr  # noqa: E402
import task_variance as tv  # noqa: E402
from nearmiss import metrics  # noqa: E402
from nearmiss import resolution as res  # noqa: E402
from nearmiss.config import FUNCTIONAL_MIN, GROSS_MIN_MULT, JUDGES, NEAR_MAX_MULT  # noqa: E402

# suite: (original rollouts, added rollouts, what was added)
SUITES = {
    "libero_spatial": ("results/rescore_spatial", "results/ladder_spatial_ext",
                       "tasks 1, 3, 5-9"),
    "libero_object": ("results/rescore_object", "results/ladder_object_ext", "tasks 5-9"),
    "libero_goal": ("results/rescore_goal", "results/ladder_goal_ext",
                    "demonstrations 6-11 of every task"),
}
POOLED = {s: f"results/pooled_{s.removeprefix('libero_')}" for s in SUITES}
FIGURE = [j for j, _ in JUDGES]  # the H1 figure's judges; GPT-5.5 was not rerun
ALL = FIGURE + ["pixtral_rubric", "smolvlm2_graded"]
ENCODERS = {"dinov2_crop50", "siglip_goal"}
QWEN_DERIVED = ["topreward_q3vl8", "q3vl8_binary", "7b_binary"]  # as in core_judge_set
N_BOOT = 2000
# Resolution curves use the paper's own bootstrap settings (resolution_curve.py).
_RES_META = json.loads((ROOT / "results" / "resolution" / "resolution.json").read_text())["metadata"]
RES_BOOT, RES_SEED = _RES_META["n_boot"], _RES_META["seed"]


def load(d, judge):
    return json.loads((ROOT / d / f"scores_{judge}.json").read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_pooled():
    """Concatenate each judge's original and added rollouts into one file.

    The two cohorts must not share an instance: pairing is by (task_id, demo),
    so a shared key would silently pair a success with another cohort's
    failures.
    """
    for suite, (orig, added, _) in SUITES.items():
        out = ROOT / POOLED[suite]
        out.mkdir(exist_ok=True)
        manifest = {}
        for j in ALL:
            a, b = load(orig, j), load(added, j)
            ids = [r["traj_id"] for r in a + b]
            assert len(ids) == len(set(ids)), (suite, j, "duplicate traj_id")
            assert not ({(r["task_id"], r["demo"]) for r in a}
                        & {(r["task_id"], r["demo"]) for r in b}), (suite, j, "shared instance")
            (out / f"scores_{j}.json").write_text(json.dumps(a + b))
            manifest[j] = {d: sha(ROOT / d / f"scores_{j}.json") for d in (orig, added)}
        (out / "SOURCES.json").write_text(json.dumps(manifest, indent=1))


def gap_ci(rows, n_boot=N_BOOT, seed=0):
    """Gross-minus-near AUROC, bootstrapping instances (the independent unit).

    Pools exactly as rung_metrics does: each failure is paired with its own
    instance's success, and the AUROC is taken over all such pairs.
    """
    S = {(r["task_id"], r["demo"]): r["score"] for r in rows if r["condition"] == "S"}
    by = collections.defaultdict(lambda: ([], []))
    for r in rows:
        k = (r["task_id"], r["demo"])
        if r["condition"] != "F" or k not in S:
            continue
        if r.get("boundary_multiple", 9) <= NEAR_MAX_MULT:
            by[k][0].append(r["score"])
        elif r.get("boundary_multiple", 0) >= GROSS_MIN_MULT:
            by[k][1].append(r["score"])
    keys = sorted(by)

    def auc(sample, band):
        s = [S[k] for k in sample for _ in by[k][band]]
        f = [x for k in sample for x in by[k][band]]
        return metrics.auroc(np.array(s), np.array(f)) if f else float("nan")

    def gap(sample):
        return auc(sample, 1) - auc(sample, 0)

    rng = np.random.default_rng(seed)
    boots = [gap([keys[i] for i in rng.integers(0, len(keys), len(keys))])
             for _ in range(n_boot)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return [float(gap(keys)), float(lo), float(hi)]


def judge_cell(rows, judge):
    m = h3.rung_metrics(rows)
    out = {k: m[k] for k in ("near_auroc", "gross_auroc", "n_near", "n_gross", "n_inst")}
    out["gap"] = gap_ci(rows)
    assert np.isclose(out["gap"][0], m["gross_auroc"] - m["near_auroc"]), judge
    out["passes_screen"] = bool(m["gross_auroc"] >= FUNCTIONAL_MIN)
    out["selection"] = sr.paired_drop(rows)
    # resolution_curve.py drops VLM judges that fail the screen; encoders stay.
    if out["passes_screen"] or judge in ENCODERS:
        r = res.resolution(rows, RES_BOOT, RES_SEED)
        out["r_star_075"] = r["r_star"]["0.75"]
        p = [p for p in r["curves"]["P_ok"] if p["x"] == 0.75]
        out["p_ok_075"] = ({k: p[0][k] for k in ("auroc", "ci", "n_inst", "n_rows")}
                           if p else None)
    return out


def summarise(cells):
    """The paper's headline statements, restated for one suite and cohort."""
    fig = {j: c for j, c in cells.items() if j in FIGURE and c["passes_screen"]}
    gaps = np.array([c["gap"][0] for c in fig.values()])
    # core_judge_set.selection: core judges that pass the screen and have a
    # selection estimate; kept fraction is the ratio of the means.
    core = {j: cells[j] for j in cjs.CORE
            if cells[j]["passes_screen"] and "easy_acc" in cells[j]["selection"]}
    base = 1 / (1 + sr.N_DISTRACT)
    g = float(np.mean([c["selection"]["easy_acc"] for c in core.values()]))
    n = float(np.mean([c["selection"]["hard_acc"] for c in core.values()]))
    pok = [cells[j]["p_ok_075"] for j in cjs.CORE
           if cells[j]["passes_screen"] and cells[j].get("p_ok_075")]
    return {
        "h1": {"functional": sorted(fig), "near_below_gross": int((gaps > 0).sum()),
               "gap_ci_above_zero": sum(c["gap"][1] > 0 for c in fig.values()),
               "gap_min": float(gaps.min()), "gap_max": float(gaps.max()),
               "gap_median": float(np.median(gaps))},
        "selection": {"judges": sorted(core), "gross": g, "near": n,
                      "kept_of_means": (n - base) / (g - base),
                      "n_significant_loss": sum(c["selection"]["drop_ci"][1] < 0
                                                for c in core.values())},
        "p_ok_075": {"n": len(pok), "above_half": sum(p["auroc"] > 0.5 for p in pok),
                     "ci_above_half": sum(p["ci"][0] is not None and p["ci"][0] > 0.5
                                          for p in pok)},
    }


def task_grid(dirs):
    """task_variance decomposition over the core judges, as core_judge_set.tasks()."""
    suites = list(dirs.items())
    cells, names = tv.build_grid(suites, cjs.CORE)
    out = tv.decompose(cells, cjs.CORE)
    out["sensitivity"] = {}
    for label, pool in (("VLM judges only", cjs.CORE_VLM), ("Qwen-derived only", QWEN_DERIVED)):
        c, _ = tv.build_grid(suites, pool)
        out["sensitivity"][label] = tv.decompose(c, pool)["task_to_judge_ratio"]
    out["task_names"] = {f"{s}:{t}": n for (s, t), n in names.items()}
    return out


def counts(d):
    rows = load(d, "7b_binary")
    return {"n_rollouts": len(rows),
            "n_inst": len({(r["task_id"], r["demo"]) for r in rows if r["condition"] == "S"}),
            "tasks": sorted({r["task_id"] for r in rows})}


def report(out):
    paper = json.loads((ROOT / "results" / "core_judge_set.json").read_text())
    print("\nH1 (Figure-3 judges passing the screen), best-of-3 selection, P_ok control")
    print(f"{'suite':16}{'cohort':10}{'inst':>5}{'near<gross':>11}{'CI>0':>6}"
          f"{'gap range':>15}{'erased':>8}{'sig loss':>9}{'P_ok>.5':>9}")
    for suite in SUITES:
        p = paper["selection"][suite]
        print(f"{suite:16}{'paper':10}{'':>5}{'':>11}{'':>6}{'':>15}"
              f"{1 - p['kept_of_means']:>8.0%}{p['n_significant_loss']:>5}/{len(p['judges'])}")
        for cohort in out["cohorts"]:
            c = out["cohorts"][cohort][suite]
            h, s, k = c["summary"]["h1"], c["summary"]["selection"], c["summary"]["p_ok_075"]
            print(f"{'':16}{cohort:10}{c['n_inst']:>5}{h['near_below_gross']:>8}/{len(h['functional'])}"
                  f"{h['gap_ci_above_zero']:>4}/{len(h['functional'])}"
                  f"{h['gap_min']:>8.2f}–{h['gap_max']:.2f}{1 - s['kept_of_means']:>8.0%}"
                  f"{s['n_significant_loss']:>5}/{len(s['judges'])}{k['above_half']:>6}/{k['n']}")
    print("\nPer judge, near / gross AUROC (original -> pooled); '-' = fails the screen")
    for suite in SUITES:
        print(f"  {suite}")
        for j in ALL:
            o, q = (out["cohorts"][c][suite]["judges"][j] for c in ("original", "pooled"))
            mark = lambda c: "" if c["passes_screen"] else " -"  # noqa: E731
            print(f"    {j:20}{o['near_auroc']:.3f}/{o['gross_auroc']:.3f}{mark(o):3}->  "
                  f"{q['near_auroc']:.3f}/{q['gross_auroc']:.3f}{mark(q):3}"
                  f"  gap {q['gap'][0]:+.3f} [{q['gap'][1]:+.3f}, {q['gap'][2]:+.3f}]")
    print("\nTask vs judge variance in near-miss AUROC (core judges)")
    t = paper["tasks"]
    print(f"  {'paper':26}{t['n_tasks']:>3} tasks  task {t['var_task']:.0%}  judge "
          f"{t['var_judge']:.0%}  ratio {t['task_to_judge_ratio']:.1f}")
    for label, t in out["tasks"].items():
        if "n_tasks" not in t:
            for s, u in t.items():
                print(f"  {label + ' ' + s:26}{u['n_tasks']:>3} tasks  task {u['var_task']:.0%}  "
                      f"judge {u['var_judge']:.0%}  ratio {u['task_to_judge_ratio']:.1f}")
            continue
        sens = ", ".join(f"{k} {v:.1f}" for k, v in t["sensitivity"].items())
        print(f"  {label:26}{t['n_tasks']:>3} tasks  task {t['var_task']:.0%}  judge "
              f"{t['var_judge']:.0%}  ratio {t['task_to_judge_ratio']:.1f}  ({sens})")


def main() -> int:
    write_pooled()
    cohorts = {"original": {s: v[0] for s, v in SUITES.items()},
               "new": {s: v[1] for s, v in SUITES.items()},
               "pooled": POOLED}
    out = {"added": {s: v[2] for s, v in SUITES.items()}, "cohorts": {}, "tasks": {}}
    for cohort, dirs in cohorts.items():
        for suite, d in dirs.items():
            print(f"{cohort}: {suite}", flush=True)
            cells = {j: judge_cell(load(d, j), j) for j in ALL}
            out["cohorts"].setdefault(cohort, {})[suite] = {
                "dir": d, **counts(d), "judges": cells, "summary": summarise(cells)}
        out["tasks"][cohort] = task_grid(dirs)
    # The Goal additions are new demonstrations of old tasks, so the cleanest
    # out-of-sample test of task dominance is the new tasks alone.
    out["tasks"]["new tasks only"] = task_grid(
        {s: SUITES[s][1] for s in ("libero_spatial", "libero_object")})
    # With all ten tasks in each suite the decomposition can be run within a
    # suite, which separates the task effect from a suite effect.
    out["tasks"]["pooled, within"] = {s: task_grid({s: d}) for s, d in POOLED.items()}
    (ROOT / "results" / "expanded_tasks.json").write_text(json.dumps(out, indent=1))
    report(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
