#!/usr/bin/env python
"""Human ratings against the judges, on the same clips (labeling/PROTOCOL.md).

Humans rated each clip on a four-point scale. "same" clips are what the judges
scored: 8 frames at 256 pixels with the task and the binary prompt's question. "best"
clips are a 512-pixel video replay of the same rollout, with the numeric tolerance
added where a task has one.

A video is a fresh replay, so its clip is left out if the replay didn't carry the
clip's label on both readings of the predicate. Judges at the better view scored the
separate 512-pixel pool, so one of its rollouts stands in for a clip only if it carries
the clip's label and, where there is an offset, ended within 5 mm of the rollout shown,
about a pixel at 256.

The ensemble score of a clip is the mean, over the raters who saw it, of each
rater's z-scored rating within that view. Each rater sees half the instances in
a view, so raw means would mix rater criteria into a pooled AUROC. Pooled AUROC is
the paper's estimator; the within-instance ranking is reported beside it and is
immune to that issue. Intervals bootstrap whole instances. Rater variation is
reported as the per-rater values, because a handful of raters can't support a
rater bootstrap.

Reads  results/human_labels/design.json, results/human_labels/raw/labels_*.json,
       results/human_labels/video_report_*.jsonl, results/pooled_*/scores_*.json,
       results/relabeled/agreed_cam512/*/scores_*.json, results/perceptibility.json
Writes results/human_labels/summary.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from nearmiss import metrics

ROOT = Path(__file__).resolve().parents[2]
SUITES = ("spatial", "object", "goal")
VIEWS = ("same", "best")
BANDS = ("S", "P_ok", "near", "gross")
JUDGE_DIR = {"same": "pooled_{}", "best": "relabeled/agreed_cam512/{}"}
STAND_IN_M = 0.005  # as scripts/generate/sample_label_clips.py
BOUNDARY_M = 0.03  # LIBERO-Spatial's predicate
CORE = ["roboreward8b", "roboreward8b_ours", "topreward_q3vl8", "q3vl8_binary", "7b_binary",
        "dinov2_crop50", "siglip_goal"]
API = ["gpt55_binary", "gpt55_zs", "claude_binary", "claude_zs"]
# Gemini 4 Argon, scored after the study for a third API family (PROTOCOL.md, Changes). Its own group, so the
# planned API mean stays as planned.
GEMINI = ["gemini_binary", "gemini_zs"]

SUCCESS_CALL = 3  # a rating of 3 or 4 calls the episode a success
# Rater screen, fixed before any label was collected. The AUROC threshold is the
# one judges must pass.
SCREEN_MIN_GROSS = 0.55
SCREEN_MIN_COMPLETION = 0.90
SCREEN_MIN_MEDIAN_RT_MS = 1500
MIN_SUBSET = 5  # smallest near-miss subset a judge AUROC is quoted on


def krippendorff_ordinal(units: list, levels: list) -> float:
    """Krippendorff's alpha, ordinal metric. `units` is a list of rating lists; missing ratings are absent."""
    idx = {v: i for i, v in enumerate(levels)}
    o = np.zeros((len(levels), len(levels)))
    for u in units:
        m = len(u)
        if m < 2:
            continue
        for i, a in enumerate(u):
            for j, b in enumerate(u):
                if i != j:
                    o[idx[a], idx[b]] += 1 / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    if n < 2:
        return float("nan")
    d2 = np.zeros_like(o)
    for c in range(len(levels)):
        for k in range(len(levels)):
            lo, hi = min(c, k), max(c, k)
            d2[c, k] = (n_c[lo: hi + 1].sum() - (n_c[c] + n_c[k]) / 2) ** 2
    observed = (o * d2).sum() / n
    expected = (np.outer(n_c, n_c) * d2).sum() / (n * (n - 1))
    return float(1 - observed / expected) if expected > 0 else float("nan")


def paired_rank(s: np.ndarray, f: np.ndarray) -> float:
    """Share of instances whose success outscores its failure, ties counted as half."""
    return float(np.mean((s > f) + 0.5 * (s == f))) if len(s) else float("nan")


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(metrics._rankdata(a), metrics._rankdata(b))[0, 1])


def ci(values) -> list:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])] if len(v) else [float("nan")] * 2


def load_raters(raw_dir: Path, design: dict) -> dict:
    """{rater: {"first": {clip: rating}, "second": {...}, "rt": [...], "pos": {clip: order}, "meta": {...}}}"""
    out: dict = {}
    for f in sorted(raw_dir.glob("labels_*.json")):
        data = json.loads(f.read_text())
        code = data.get("rater", "")
        if code not in design["rater_group"]:  # the pilot code and strays
            continue
        if code in out and len(data["trials"]) <= out[code]["meta"]["n_trials"]:
            continue  # an earlier saved copy
        first, second, pos, rts = {}, {}, {}, []
        for t in sorted((t for t in data["trials"] if t["block"] > 0), key=lambda t: t["pos"]):
            c = t["clip"]
            if c not in design["clips"]:
                raise ValueError(f"{f.name}: unknown clip {c}")
            rts.append(t["rt_ms"])
            if c in first:
                second[c] = int(t["rating"])
            else:
                first[c] = int(t["rating"])
                pos[c] = t["pos"]
        out[code] = {"first": first, "second": second, "rt": rts, "pos": pos,
                     "meta": {"group": design["rater_group"][code], "n_trials": len(data["trials"]),
                              "started": data.get("started"), "finished": data.get("finished"),
                              "screen": data.get("screen"), "undos": data.get("undos")}}
    return out


def rater_z(rater: dict, design: dict) -> dict:
    """Each of a rater's ratings as a z-score within its view. A rater who never varies scores 0."""
    by_view = defaultdict(list)
    for c in rater["first"]:
        by_view[design["clips"][c]["view"]].append(c)
    z = {}
    for cs in by_view.values():
        vals = np.array([rater["first"][c] for c in cs], float)
        sd = vals.std()
        for c, v in zip(cs, vals):
            z[c] = float((v - vals.mean()) / sd) if sd > 0 else 0.0
    return z


def aligned(design: dict, view: str, suite: str, scores: dict, keep=None) -> tuple:
    """Instances with a score for all four bands: (keys, {band: array}, {band: [clip]}), same order throughout."""
    by_inst: dict = defaultdict(dict)
    for c, v in design["clips"].items():
        if v["view"] == view and v["suite"] == suite and v["band"] in BANDS and c in scores:
            by_inst[(v["task_id"], v["demo"])][v["band"]] = c
    keys = sorted(k for k, b in by_inst.items() if len(b) == len(BANDS) and (keep is None or k in keep))
    clips = {b: [by_inst[k][b] for k in keys] for b in BANDS}
    return keys, {b: np.array([scores[c] for c in clips[b]], float) for b in BANDS}, clips


def contrast_stats(a: dict) -> dict:
    """The point estimates for one judge or ensemble."""
    near, gross = metrics.auroc(a["S"], a["near"]), metrics.auroc(a["S"], a["gross"])
    return {"near": near, "gross": gross, "gap": gross - near,
            "near_paired": paired_rank(a["S"], a["near"]), "gross_paired": paired_rank(a["S"], a["gross"]),
            "pushed_ok": metrics.auroc(a["S"], a["P_ok"])}


def screen_raters(raters: dict, design: dict) -> tuple:
    included, report = [], {}
    for code, r in sorted(raters.items()):
        g = design["groups"][r["meta"]["group"]]
        assigned = set(g["block1"]) | set(g["block2"])
        done = len(set(r["first"]) & assigned) / len(assigned)
        same = [c for c in r["first"] if design["clips"][c]["view"] == "same"]
        s = [r["first"][c] for c in same if design["clips"][c]["band"] == "S"]
        f = [r["first"][c] for c in same if design["clips"][c]["band"] == "gross"]
        gross = metrics.auroc(s, f)
        rt = float(np.median(r["rt"])) if r["rt"] else float("nan")
        why = []
        if done < SCREEN_MIN_COMPLETION:
            why.append("incomplete")
        if not gross >= SCREEN_MIN_GROSS:
            why.append("gross_screen")
        if not rt >= SCREEN_MIN_MEDIAN_RT_MS:
            why.append("too_fast")
        report[code] = {"group": r["meta"]["group"], "completion": done, "gross_auroc_same": gross,
                        "median_rt_ms": rt, "excluded_for": why, "undos": r["meta"]["undos"],
                        "screen": r["meta"]["screen"]}
        if not why:
            included.append(code)
    return included, report


def ensemble(raters: dict, codes: list, design: dict) -> tuple:
    """{clip: mean z-score} and {clip: [raw ratings]} over the given raters."""
    z_all, raw = defaultdict(list), defaultdict(list)
    for code in codes:
        z = rater_z(raters[code], design)
        for c, rating in raters[code]["first"].items():
            z_all[c].append(z[c])
            raw[c].append(rating)
    return {c: float(np.mean(v)) for c, v in z_all.items()}, dict(raw)


def stands_in(row: dict, clip: dict) -> bool:
    """Can this judge row from the 512-pixel pool speak for the rollout a rater watched?"""
    if (row["condition"] == "F") != (clip["condition"] == "F"):
        return False
    a, b = row.get("target_offset_m"), clip.get("offset_m")
    return a is None or b is None or abs(a - b) < STAND_IN_M


def judge_scores(results: Path, design: dict) -> dict:
    """{view: {judge: {clip: score}}}. Scores come by rollout id, per suite."""
    traj = defaultdict(dict)
    for c, v in design["clips"].items():
        if v["band"] in BANDS:
            traj[(v["view"], v["suite"])][v["traj_id"]] = c
    out: dict = {v: defaultdict(dict) for v in VIEWS}
    for view in VIEWS:
        for suite in SUITES:
            for f in sorted((results / JUDGE_DIR[view].format(suite)).glob("scores_*.json")):
                rows = json.loads(f.read_text())
                judge = f.stem.replace("scores_", "")
                for r in rows:
                    c = traj[(view, suite)].get(r["traj_id"])
                    if c is None or r.get("score") is None:
                        continue
                    if view == "same" or stands_in(r, design["clips"][c]):
                        out[view][judge][c] = float(r["score"])
    return out


def load_video_report(results: Path) -> dict:
    """{clip: what the video a rater watched actually did}, from render_label_videos.py."""
    out = {}
    for f in sorted((results / "human_labels").glob("video_report_*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            out[r["clip"]] = r  # a rerender's line comes later and wins
    return out


def unusable_videos(design: dict, report: dict) -> list[str]:
    """Clips whose video didn't carry the clip's label, or that have no video at all."""
    return sorted(c for c, v in design["clips"].items() if v["view"] == "best" and v["band"] in BANDS
                  and not report.get(c, {}).get("label_ok", False))


def step_at_boundary(design: dict, view: str, suite: str, scores: dict, n_boot: int, seed: int,
                     threshold: float = BOUNDARY_M, bandwidth: float = 0.02) -> dict:
    """The jump in score at the predicate's distance, with a slope in distance on each side.

    Across the pushed successes and near failures ending close to the threshold, with task
    effects, as scripts/analyze/completion_jump.py does within instances. A person or judge
    who checks completion falls at the threshold beyond what the distance alone predicts;
    the people's figure says whether that step can be seen at all at this view.
    """
    rows = [(v["task_id"], v["demo"], float(v["condition"] == "F"), v["offset_m"] - threshold, scores[c])
            for c, v in design["clips"].items()
            if v["view"] == view and v["suite"] == suite and v["band"] in ("P_ok", "near") and c in scores
            and v.get("offset_m") is not None and abs(v["offset_m"] - threshold) <= bandwidth]
    fails = sum(r[2] for r in rows)
    if fails < MIN_SUBSET or len(rows) - fails < MIN_SUBSET:
        return {"n_rows": len(rows)}

    def fit(sample):
        by_task = defaultdict(list)
        for r in sample:
            by_task[r[0]].append(r)
        X, y = [], []
        for rs in by_task.values():
            a = np.array([[r[2], r[3] * (r[3] < 0), r[3] * (r[3] >= 0)] for r in rs])
            b = np.array([r[4] for r in rs], float)
            X.append(a - a.mean(axis=0))
            y.append(b - b.mean())
        return float(-np.linalg.lstsq(np.vstack(X), np.concatenate(y), rcond=None)[0][0])

    by_inst = defaultdict(list)
    for r in rows:
        by_inst[r[:2]].append(r)
    inst = list(by_inst.values())
    rng = np.random.default_rng(seed)
    boots = [fit([r for i in rng.integers(0, len(inst), len(inst)) for r in inst[i]]) for _ in range(n_boot)]
    return {"penalty": fit(rows), "ci": ci(boots), "n_rows": len(rows), "n_failed": int(fails),
            "n_instances": len(inst)}


def compare(design, view, suite, human, judges, n_boot, seed, functional=None) -> dict:
    """Human ensemble and every judge on the same instances, with paired bootstrap differences.

    `functional` is the set of judges the paper counts as functional on this suite and view; "core_pass"
    averages the core judges in it. Without it, a judge counts if it passes the gross screen on these clips.
    """
    keys, h, _ = aligned(design, view, suite, human)
    if len(keys) < 2:
        return {"n_instances": len(keys)}
    rng = np.random.default_rng(seed)
    n = len(keys)
    idx = rng.integers(0, n, (n_boot, n))
    sub = lambda a, i: {b: a[b][i] for b in BANDS}  # noqa: E731
    h_b = [contrast_stats(sub(h, i)) for i in idx]
    out = {"n_instances": n, "human": {**contrast_stats(h),
                                       "ci": {m: ci([b[m] for b in h_b]) for m in h_b[0]}},
           "judges": {}, "groups": {}}

    in_judge = {}
    for judge, scores in judges.items():
        kj, a, _ = aligned(design, view, suite, scores, keep=set(keys))
        if len(kj) < 2:
            continue
        in_judge[judge] = set(kj)
        pos = [keys.index(k) for k in kj]
        hj = sub(h, pos)
        rng2 = np.random.default_rng(seed + 1)
        idx2 = rng2.integers(0, len(kj), (n_boot, len(kj)))
        stats = contrast_stats(a)
        boot_j, boot_h = [], []
        for i in idx2:
            boot_j.append(contrast_stats(sub(a, i)))
            boot_h.append(contrast_stats(sub(hj, i)))
        out["judges"][judge] = {
            **stats, "n_instances": len(kj), "passes_screen": bool(stats["gross"] >= SCREEN_MIN_GROSS),
            "ci": {m: ci([b[m] for b in boot_j]) for m in stats},
            "human_minus_judge": {m: {"estimate": contrast_stats(hj)[m] - stats[m],
                                      "ci": ci([bh[m] - bj[m] for bh, bj in zip(boot_h, boot_j)])}
                                  for m in ("near", "gross", "gap", "near_paired", "pushed_ok")},
        }

    # Each group's mean is over the instances all its judges have, with people on those same instances.
    # "core_pass" keeps only the core judges the paper counts as functional on this suite (its gross screen on
    # the whole pool). It was added after the first labels came in (PROTOCOL.md, Changes); "core" is as planned.
    passing = [j for j in CORE if j in out["judges"]
               and (j in functional if functional is not None else out["judges"][j]["passes_screen"])]
    for name, members in (("core", CORE), ("core_pass", passing), ("api", API), ("gemini", GEMINI)):
        have = [j for j in members if j in in_judge]
        common = sorted(set.intersection(*(in_judge[j] for j in have))) if have else []
        if len(common) < 2:
            continue
        pos = [keys.index(k) for k in common]
        hc = sub(h, pos)
        idx3 = np.random.default_rng(seed + 2).integers(0, len(common), (n_boot, len(common)))
        arrays = {j: aligned(design, view, suite, judges[j], keep=set(common))[1] for j in have}
        metrics_used = ("near", "gross", "gap", "pushed_ok")
        est = {m: float(np.mean([contrast_stats(arrays[j])[m] for j in have])) for m in metrics_used}
        boots = {j: [contrast_stats(sub(arrays[j], i)) for i in idx3] for j in have}
        boot = {m: np.mean([[b[m] for b in boots[j]] for j in have], axis=0) for m in metrics_used}
        hc_b = [contrast_stats(sub(hc, i)) for i in idx3]
        hc_stats = contrast_stats(hc)
        out["groups"][name] = {
            "judges": have, "n_instances": len(common), **est, "ci": {m: ci(boot[m]) for m in est},
            "human_on_these": {m: hc_stats[m] for m in est},
            "human_minus_group": {m: {"estimate": hc_stats[m] - est[m],
                                      "ci": ci(np.array([b[m] for b in hc_b]) - boot[m])} for m in est},
        }
    return out


def call_rates(design, view, suite, raw) -> dict:
    """Share of ratings calling the episode a success, by band and by the rung it was generated at."""
    bins = defaultdict(list)
    for c, v in design["clips"].items():
        if v["view"] == view and v["suite"] == suite and c in raw and v["band"] in BANDS:
            bins[("band", v["band"])] += raw[c]
            bins[("rung", v["rung"])] += raw[c]
    out = {"by_band": {}, "by_rung": {}}
    for (kind, k), r in sorted(bins.items(), key=lambda x: str(x[0])):
        out["by_" + kind][str(k)] = {"n": len(r), "called_success": float(np.mean(np.array(r) >= SUCCESS_CALL)),
                                     "mean_rating": float(np.mean(r))}
    return out


def visible_near_misses(design, view, suite, raw, judges, n_boot, seed) -> dict:
    """Near-misses most raters called failures, and how the judges do on those and on the rest."""
    keys, _, clips = aligned(design, view, suite, {c: 0.0 for c in raw})
    if not keys:
        return {"n_near": 0}
    called_fail = np.array([np.mean(np.array(raw[c]) < SUCCESS_CALL) > 0.5 for c in clips["near"]])
    rng = np.random.default_rng(seed)
    boot = [called_fail[rng.integers(0, len(keys), len(keys))].mean() for _ in range(n_boot)]
    rungs = [design["clips"][c]["rung"] for c in clips["near"]]
    out = {"n_near": len(keys), "n_visible": int(called_fail.sum()), "share_visible": float(called_fail.mean()),
           "ci": ci(boot),
           "by_rung": {str(m): float(called_fail[np.array(rungs) == m].mean()) for m in sorted(set(rungs))},
           "judges": {}}
    for judge, scores in judges.items():
        have = [i for i in range(len(keys)) if clips["S"][i] in scores and clips["near"][i] in scores]
        vis = [i for i in have if called_fail[i]]
        hid = [i for i in have if not called_fail[i]]
        row = {"n_visible": len(vis), "n_not_visible": len(hid)}
        for name, sel in (("visible", vis), ("not_visible", hid)):
            row[name] = (metrics.auroc([scores[clips["S"][i]] for i in sel], [scores[clips["near"][i]] for i in sel])
                         if len(sel) >= MIN_SUBSET else None)
        out["judges"][judge] = row
    return out


def accepted_pushed(design, view, suite, raw, judges) -> dict:
    """Do judges still penalise a pushed success that most people accept? The displacement claim rests on this."""
    keys, _, clips = aligned(design, view, suite, {c: 0.0 for c in raw})
    if not keys:
        return {"n": 0}
    accepted = [np.mean(np.array(raw[c]) >= SUCCESS_CALL) > 0.5 for c in clips["P_ok"]]
    out = {"n": len(keys), "n_accepted": int(np.sum(accepted)), "judges": {}}
    for judge, scores in judges.items():
        have = [i for i in range(len(keys)) if clips["S"][i] in scores and clips["P_ok"][i] in scores]
        row = {}
        for name, sel in (("accepted", [i for i in have if accepted[i]]), ("rejected", [i for i in have if not accepted[i]])):
            row["n_" + name] = len(sel)
            row[name] = (metrics.auroc([scores[clips["S"][i]] for i in sel], [scores[clips["P_ok"][i]] for i in sel])
                         if len(sel) >= MIN_SUBSET else None)
        out["judges"][judge] = row
    return out


def disagreements(design, view, suite, raw) -> list:
    """Clips where most raters overrule the simulator, for a person to look at."""
    out = []
    for c, v in sorted(design["clips"].items()):
        if v["view"] != view or v["suite"] != suite or c not in raw or v["band"] not in BANDS:
            continue
        share = float(np.mean(np.array(raw[c]) >= SUCCESS_CALL))
        sim_success = v["band"] in ("S", "P_ok")
        if (sim_success and share < 0.5) or (not sim_success and share > 0.5):
            out.append({"traj_id": v["traj_id"], "task_id": v["task_id"], "band": v["band"], "multiple": v["multiple"],
                        "share_called_success": share, "n_ratings": len(raw[c])})
    return out


def agreement(raters, codes, design) -> dict:
    out = {}
    for view in VIEWS:
        for group in ("A", "B"):
            members = [c for c in codes if raters[c]["meta"]["group"] == group]
            if len(members) < 2:
                continue
            units = defaultdict(list)
            for m in members:
                for c, rating in raters[m]["first"].items():
                    if design["clips"][c]["view"] == view:
                        units[c].append(rating)
            near = [u for c, u in units.items() if design["clips"][c]["band"] == "near"]
            out[f"{view}/{group}"] = {"raters": len(members), "alpha_all": krippendorff_ordinal(list(units.values()), [1, 2, 3, 4]),
                                      "alpha_near": krippendorff_ordinal(near, [1, 2, 3, 4])}
    pairs = [(raters[c]["first"][k], raters[c]["second"][k]) for c in codes for k in raters[c]["second"]]
    out["test_retest"] = {"n_pairs": len(pairs)}
    if pairs:
        a, b = np.array(pairs).T
        out["test_retest"].update(same_rating=float((a == b).mean()),
                                  same_call=float(((a >= SUCCESS_CALL) == (b >= SUCCESS_CALL)).mean()))
    return out


def practice_effect(raters, codes, design) -> dict:
    """Near AUROC in the first and second half of each block, averaged over raters. Discloses learning."""
    out = {}
    for view in VIEWS:
        halves = {"first_half": [], "second_half": []}
        for code in codes:
            r = raters[code]
            cs = sorted((c for c in r["first"] if design["clips"][c]["view"] == view), key=lambda c: r["pos"][c])
            for name, part in (("first_half", cs[: len(cs) // 2]), ("second_half", cs[len(cs) // 2:])):
                s = [r["first"][c] for c in part if design["clips"][c]["band"] == "S"]
                f = [r["first"][c] for c in part if design["clips"][c]["band"] == "near"]
                if s and f:
                    halves[name].append(metrics.auroc(s, f))
        out[view] = {k: float(np.mean(v)) if v else None for k, v in halves.items()}
    return out


def shift_tiers(design, suite, human, judges, percept) -> dict:
    """Same-view near-misses by how far the target object moved in the image (within-suite thirds)."""
    keys, h, clips = aligned(design, "same", suite, human)
    shift = [percept.get((suite, design["clips"][c]["traj_id"])) for c in clips["near"]]
    have = [i for i, s in enumerate(shift) if s is not None]
    if len(have) < 9:
        return {"n": len(have)}
    order = sorted(have, key=lambda i: shift[i])
    tiers = [order[: len(order) // 3], order[len(order) // 3: 2 * len(order) // 3], order[2 * len(order) // 3:]]
    out = {"n": len(have), "tiers": []}
    core = {j: judges[j] for j in CORE if j in judges}
    for t in tiers:
        row = {"median_shift_px": float(np.median([shift[i] for i in t])), "n": len(t),
               "human_near": metrics.auroc(h["S"][t], h["near"][t])}
        vals = []
        for scores in core.values():
            pick = [i for i in t if clips["S"][i] in scores and clips["near"][i] in scores]
            if len(pick) >= 2:
                vals.append(metrics.auroc([scores[clips["S"][i]] for i in pick], [scores[clips["near"][i]] for i in pick]))
        row["core_mean_near"] = float(np.mean(vals)) if vals else None
        out["tiers"].append(row)
    # Within a task, does a person's confidence fall as the object moves further? Failures only.
    by_task = defaultdict(list)
    for band in ("near", "gross"):
        for c in clips[band]:
            s = percept.get((suite, design["clips"][c]["traj_id"]))
            if s is not None:
                by_task[design["clips"][c]["task_id"]].append((s, human[c]))
    rhos = [spearman(*zip(*v)) for v in by_task.values() if len(v) >= 4]
    rhos = [r for r in rhos if np.isfinite(r)]
    out["within_task_rho_failures"] = float(np.mean(rhos)) if rhos else None
    return out


def task_level(design, view, human, judges) -> dict:
    """Per-task near AUROC for people and for the core judges. Two or three instances per task: exploratory."""
    tasks = sorted({(v["suite"], v["task_id"]) for v in design["clips"].values() if v["band"] in BANDS})
    rows = {}
    for suite, t in tasks:
        keys, h, clips = aligned(design, view, suite, human)
        sel = [i for i, k in enumerate(keys) if k[0] == t]
        if len(sel) < 2:
            continue
        vals = []
        for j in CORE:
            if j in judges:
                pick = [i for i in sel if clips["S"][i] in judges[j] and clips["near"][i] in judges[j]]
                if len(pick) >= 2:
                    vals.append(metrics.auroc([judges[j][clips["S"][i]] for i in pick],
                                              [judges[j][clips["near"][i]] for i in pick]))
        rows[f"{suite}/t{t}"] = {"n": len(sel), "human_near": metrics.auroc(h["S"][sel], h["near"][sel]),
                                 "core_mean_near": float(np.mean(vals)) if vals else None}
    usable = [r for r in rows.values() if r["core_mean_near"] is not None]
    return {"tasks": rows, "rho_human_vs_core": spearman([r["human_near"] for r in usable],
                                                         [r["core_mean_near"] for r in usable])}


def load_functional(results: Path, labels: str | None) -> dict | None:
    """{view: {suite: set of judges}} the paper counts as functional (gross screen on the whole pool), or None.

    Same view: the 256-pixel pools under the study's labels (final_labels.py). Better view: the 512-pixel pools
    (rebuttal_checks.py, variant cam512).
    """
    label = labels or "agreed"
    try:
        same = json.loads((results / "final_labels_summary.json").read_text())["variants"][label]["suites"]
        best = json.loads((results / f"rebuttal_checks_{label}.json").read_text())["variants"]["cam512"]
    except (OSError, KeyError, ValueError):
        return None
    out = {"same": {}, "best": {}}
    for suite in SUITES:
        key = f"libero_{suite}"
        out["same"][suite] = {j for j, v in same[key]["judges"].items() if v["passes_screen"]}
        out["best"][suite] = set(best[key]["functional"])
    return out


def analyse(design: dict, raters: dict, judges: dict, percept: dict, n_boot: int = 2000, seed: int = 0,
            unusable: list | tuple = (), functional: dict | None = None) -> dict:
    included, screen = screen_raters(raters, design)
    human, raw = ensemble(raters, included, design)
    # Rated, but the video shown did something other than its clip's label says.
    for c in unusable:
        human.pop(c, None)
        raw.pop(c, None)
    out = {"design": {"instances": len(design["instances"]), "seed": design["seed"], "labels": design.get("labels"),
                      "videos_left_out": len(unusable)},
           "raters": {"screen": screen, "included": included},
           "agreement": agreement(raters, included, design),
           "practice_effect": practice_effect(raters, included, design),
           "per_rater": {}, "suites": {}, "tasks": {}}
    for view in VIEWS:
        out["tasks"][view] = task_level(design, view, human, judges[view])
        for suite in SUITES:
            key = f"{suite}/{view}"
            out["suites"][key] = {
                "compare": compare(design, view, suite, human, judges[view], n_boot, seed,
                                   functional=functional[view][suite] if functional else None),
                "call_rates": call_rates(design, view, suite, raw),
                "visible": visible_near_misses(design, view, suite, raw, judges[view], n_boot, seed),
                "accepted_pushed": accepted_pushed(design, view, suite, raw, judges[view]),
                "disagreements": disagreements(design, view, suite, raw),
            }
            if view == "same":
                out["suites"][key]["shift"] = shift_tiers(design, suite, human, judges[view], percept)
            if suite == "spatial":
                out["suites"][key]["step_at_3cm"] = {
                    "human": step_at_boundary(design, view, suite, human, n_boot, seed),
                    "judges": {j: step_at_boundary(design, view, suite, s, n_boot, seed) for j, s in judges[view].items()}}
    for code in included:
        r = raters[code]
        per = {}
        for view in VIEWS:
            for suite in SUITES:
                _, a, _ = aligned(design, view, suite, {c: float(v) for c, v in r["first"].items()})
                if len(a["S"]) >= 2:
                    per[f"{suite}/{view}"] = contrast_stats(a)
        out["per_rater"][code] = per
    return out


def load_percept(results: Path) -> dict:
    rows = json.loads((results / "perceptibility.json").read_text())["rows"]
    return {(r["suite"].replace("libero_", ""), r["traj_id"]): r.get("obj_shift_px") for r in rows}


def digest(s: dict) -> None:
    def f(x):
        return "  .  " if x is None or x != x else f"{x:.3f}"

    print("raters", s["raters"]["included"], "excluded",
          {c: r["excluded_for"] for c, r in s["raters"]["screen"].items() if r["excluded_for"]})
    print(f"{'suite/view':16s}{'n':>4s}{'near':>7s}{'gross':>7s}{'gap':>7s}{'pushOK':>8s}"
          f"   core near/gap   passing core    api near/gap  gemini near/gap  visible")
    for key, v in s["suites"].items():
        c = v["compare"]
        if "human" not in c:
            print(f"{key:16s}{c['n_instances']:4d}")
            continue
        h, g = c["human"], c["groups"]
        core, passing, api = g.get("core", {}), g.get("core_pass", {}), g.get("api", {})
        gem = g.get("gemini", {})
        print(f"{key:16s}{c['n_instances']:4d}{f(h['near']):>7s}{f(h['gross']):>7s}{f(h['gap']):>7s}{f(h['pushed_ok']):>8s}"
              f"   {f(core.get('near'))}/{f(core.get('gap'))}   {f(passing.get('near'))}/{f(passing.get('gap'))}"
              f"   {f(api.get('near'))}/{f(api.get('gap'))}  {f(gem.get('near'))}/{f(gem.get('gap'))}"
              f"   {f(v['visible'].get('share_visible'))}")
    print("agreement", json.dumps(s["agreement"], default=float))
    print("practice", json.dumps(s["practice_effect"], default=float))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--raw", type=Path, default=None, help="default: <results>/human_labels/raw")
    p.add_argument("--out", type=Path, default=None, help="default: <results>/human_labels/summary.json")
    p.add_argument("--n-boot", type=int, default=2000)
    args = p.parse_args()

    design = json.loads((args.results / "human_labels" / "design.json").read_text())
    raters = load_raters(args.raw or args.results / "human_labels" / "raw", design)
    if not raters:
        raise SystemExit("no labels found")
    unusable = unusable_videos(design, load_video_report(args.results))
    if unusable:
        print(f"{len(unusable)} better-view clips left out: the video didn't carry the clip's label")
    functional = load_functional(args.results, design.get("labels"))
    if functional is None:
        print("no functional judge sets found; core_pass falls back to the screen on these clips")
    summary = analyse(design, raters, judge_scores(args.results, design), load_percept(args.results), args.n_boot,
                      unusable=unusable, functional=functional)
    out = args.out or args.results / "human_labels" / "summary.json"
    out.write_text(json.dumps(summary, indent=1, default=float))
    digest(summary)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
