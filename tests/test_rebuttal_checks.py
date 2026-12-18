"""The new calculators in scripts/analyze/rebuttal_checks.py, against hand values and the paper's."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analyze"))
import h3_experiment as h3  # noqa: E402
import rebuttal_checks as rc  # noqa: E402

from nearmiss import metrics  # noqa: E402


def row(task, demo, cond, score, mult=None, offset=None):
    r = {"task_id": task, "demo": demo, "condition": cond, "score": float(score),
         "success": cond != "F", "traj_id": f"t{task}_{demo}_{cond}_{mult}_{score}",
         "target_offset_m": offset}
    if mult is not None:
        r["boundary_multiple"] = mult
    return r


def toy(seed=0, n=12):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        d = f"demo_{i}"
        rows.append(row(0, d, "S", rng.uniform(.5, 1)))
        rows.append(row(0, d, "P_ok", rng.uniform(0, .2), 1.0))  # never counted as a failure
        for m in (1.0, 1.15, 1.35):
            rows.append(row(0, d, "F", rng.uniform(.3, .9), m))
        for m in (2.5, 4.0):
            rows.append(row(0, d, "F", rng.uniform(0, .6), m))
    return rows


def bound(rows):
    c = rc.Cell(rows)
    return c, c.bind({k: i for i, k in enumerate(c.keys)})


def test_band_matches_rung_metrics():
    rows = toy()
    _, b = bound(rows)
    m = h3.rung_metrics(rows)
    p = b.point()
    assert np.isclose(p["near"], m["near_auroc"]) and np.isclose(p["gross"], m["gross_auroc"])


def test_weights_equal_duplicated_instances():
    rows = toy()
    c, b = bound(rows)
    w = np.zeros(len(c.keys))
    w[0], w[3], w[5] = 3, 1, 2
    dup = []
    for i, n in enumerate(w.astype(int)):
        for copy in range(n):
            dup += [dict(r, demo=f"{r['demo']}#{copy}") for r in rows if rc.key(r) == c.keys[i]]
    m = h3.rung_metrics(dup)
    assert np.isclose(b.near.auroc(w), m["near_auroc"])
    assert np.isclose(b.gross.auroc(w), m["gross_auroc"])


def test_paired_and_once_by_hand():
    # Unequal failure counts, so counting a success once and once per failure differ.
    rows = [row(0, "a", "S", .9), row(0, "a", "F", .5, 1.0),
            row(0, "b", "S", .2), row(0, "b", "F", .5, 1.0), row(0, "b", "F", .1, 1.15)]
    _, b = bound(rows)
    w = np.ones(2)
    assert np.isclose(b.near.paired(w), (1.0 + .5) / 2)
    assert np.isclose(b.near.auroc_once(w), 4 / 6)  # S .9 beats all three, S .2 beats .1
    assert np.isclose(b.near.auroc(w), 5 / 9)       # S .2 counted twice: (3 + 1 + 1) / 9
    assert np.isclose(b.near.auroc_once(w), metrics.auroc([.9, .2], [.5, .5, .1]))
    assert np.isclose(b.near.auroc(w), metrics.auroc([.9, .2, .2], [.5, .5, .1]))


def test_ties_count_half_in_every_estimator():
    rows = [row(0, "a", "S", .5), row(0, "a", "F", .5, 1.0)]
    _, b = bound(rows)
    w = np.ones(1)
    assert b.near.auroc(w) == .5 and b.near.auroc_once(w) == .5 and b.near.paired(w) == .5


def test_kept_of_means_is_the_ratio_of_mean_advantages():
    out = rc.kept_of_means([(.8, .5), (.6, .4)])
    assert np.isclose(out["kept"], (.45 - 1 / 3) / (.7 - 1 / 3))
    assert np.isclose(out["erased"], 1 - out["kept"]) and out["n"] == 2
    assert rc.kept_of_means([])["n"] == 0
    assert np.isnan(rc.kept_of_means([(.2, .1)])["kept"])  # no advantage to keep


def test_boot_weights_are_instance_resamples():
    w = rc.boot_weights(7, 50, 0)
    assert w.shape == (50, 7) and (w.sum(axis=1) == 7).all() and w.min() >= 0
    assert (rc.boot_weights(7, 50, 0) == w).all() and (rc.boot_weights(7, 50, 1) != w).any()


def test_ci_ignores_nan_and_uses_percentiles():
    a = list(np.arange(1001.0)) + [float("nan")]
    assert np.allclose(rc.ci(a), [25, 975])
    assert all(np.isnan(x) for x in rc.ci([float("nan")]))


def test_bound_of_scales_by_the_gross_drop():
    b = rc.bound_of({"estimate": [.02, -.02, .06]}, .2)
    assert b["largest_compatible"] == .06 and b["smallest_compatible"] == -.02
    assert np.isclose(b["largest_as_share_of_gross_drop"], .3)
    assert np.isclose(b["min_detectable_80pct_power"], 2.8 * .08 / 3.92)
    assert np.isnan(rc.bound_of({"estimate": [0, -1, 1]}, 0.0)["largest_as_share_of_gross_drop"])


def test_holm():
    out = rc.holm({"a": .01, "b": .04, "c": .03})
    assert np.isclose(out["a"], .03) and np.isclose(out["c"], .06) and np.isclose(out["b"], .06)


def test_selection_arrays_agree_with_paired_drop():
    rows = toy()
    win = rc.selection_arrays(rows)
    s = rc.sr.paired_drop(rows, n_boot=1)
    assert np.isclose(np.mean([v[0] for v in win.values()]), s["easy_acc"])
    assert np.isclose(np.mean([v[1] for v in win.values()]), s["hard_acc"])


def test_policy_win_splits_ties():
    scores = np.array([.9, .9, .1, .5])
    ok = np.array([True, False, True, False])
    triples = np.array([[0, 1, 2], [0, 2, 3], [1, 2, 3]])
    # A tie between a success and a failure is half; a clear top is 1 or 0.
    assert np.allclose(rc.policy_win(scores, ok, triples), [.5, 1.0, 0.0])


def test_sweep_instance_monotone_and_flicker():
    mags = list(np.arange(.1, 2.01, .1))
    clean = {"magnitudes": mags, "success": [int(m < .95) for m in mags], "bisected_boundary": 1.0}
    a = rc.sweep_instance(clean)
    assert a["monotone"] and a["flips"] == 1 and np.isclose(a["first_over_b"], 1.0)
    assert a["near_kept"]["first"] == 3 and a["gross_kept_sustained"] == 2
    # One isolated failure at 0.3: the first failure moves, the sustained one does not.
    ok = [int(m < .95) for m in mags]
    ok[2] = 0
    b = rc.sweep_instance({"magnitudes": mags, "success": ok, "bisected_boundary": 1.0})
    assert not b["monotone"] and b["flips"] == 3
    assert np.isclose(b["first_over_b"], .3) and np.isclose(b["sustained_over_b"], 1.0)
    assert b["near_to_gross"]["first"] == 3 and b["near_kept"]["sustained"] == 3


def test_sweep_sustained_run_can_start_above_the_boundary():
    # The bisection stopped on an isolated failure at 0.5; the run starts at 1.0.
    mags = list(np.arange(.1, 2.01, .1))
    ok = [int(m < .95) for m in mags]
    ok[4] = 0
    a = rc.sweep_instance({"magnitudes": mags, "success": ok, "bisected_boundary": .5})
    assert a["b_before_sustained_run"] and np.isclose(a["sustained_over_b"], 2.0)
    assert np.isclose(a["first_over_b"], 1.0)
    # Against the run, rungs at 1x to 1.35x of b sit below it, and 2.5x of b is only 1.25x of it.
    assert a["near_below_one"]["sustained"] == 3 and a["gross_kept_sustained"] == 0


def test_sweep_run_must_be_five_points():
    mags = list(np.arange(.1, 2.01, .1))
    ok = [int(m < .95) for m in mags]
    ok[2:5] = [0, 0, 0]  # a run of three is not sustained
    a = rc.sweep_instance({"magnitudes": mags, "success": ok, "bisected_boundary": 1.0})
    assert np.isclose(a["sustained_over_b"], 1.0)
    ok[2:7] = [0] * 5  # a run of five is
    b = rc.sweep_instance({"magnitudes": mags, "success": ok, "bisected_boundary": 1.0})
    assert np.isclose(b["sustained_over_b"], .3)


def test_sweep_bands_are_exact_at_the_edge():
    # b * 2.5 / b is 2.4999999999999996 for this b, which used to read as a lost gross rung.
    b = 0.12187500000000001
    assert b * 2.5 / b < 2.5
    mags = list(np.arange(.005, .6, .005))
    a = rc.sweep_instance({"magnitudes": mags, "success": [int(m < b) for m in mags],
                           "bisected_boundary": b})
    assert a["gross_kept_sustained"] == 2


def test_first_failure_within_the_bisection_bracket_counts_as_agreement():
    assert np.isclose(rc.BISECT_BRACKET, (1.2 - .05) / 64)
    mags = list(np.arange(.005, 1.0, .005))
    a = rc.sweep_instance({"magnitudes": mags, "success": [int(m < .49) for m in mags],
                           "bisected_boundary": .5})
    assert a["first_within_bracket"] and a["near_kept"]["first"] == 2 and a["near_kept"]["first_bracket"] == 3


def _matched_rows(extra):
    """Two tasks whose distance scales differ; failing costs `extra` on top of a distance trend.

    Each instance has its own boundary in centimetres, so within a task successes
    and failures overlap in distance, as they do in the real rollouts.
    """
    rng = np.random.default_rng(1)
    rows = []
    for t, (scale, slope) in enumerate([(.05, 4.0), (.20, .5)]):
        for i in range(40):
            d = f"demo_{i}"
            rows.append(row(t, d, "S", 1.0, offset=0.0))
            cut = scale * rng.uniform(.7, 1.3)
            for m in (.5, .75, 1.0, 1.15, 1.35):
                off = scale * m * rng.uniform(.9, 1.1)
                failed = off > cut
                drop = slope * off + (extra if failed else 0.0)
                rows.append(row(t, d, "F" if failed else "P_ok", 1.0 - drop, m, off))
    return rows


def test_within_task_gap_recovers_the_failure_penalty():
    for extra in (0.0, 0.05):
        rows = _matched_rows(extra)
        S = {rc.key(r): r for r in rows if r["condition"] == "S"}
        pert = [r for r in rows if r["condition"] != "S"]
        out = rc.within_task_gap(S, pert, n_boot=50)
        assert out["n_tasks"] == 2 and out["thin"]  # two tasks is too few to quote
        assert np.isclose(out["estimate"][0], extra, atol=.01)
        assert out["estimate"][1] <= out["estimate"][0] <= out["estimate"][2]


def test_within_task_gap_uses_only_the_overlap():
    rows = _matched_rows(.05)
    # Failures far past any success, with a wild score: outside the band they would dominate.
    for i in range(40):
        rows.append(row(0, f"demo_{i}", "F", -20.0, 4.0, .5 + i / 1000))
    S = {rc.key(r): r for r in rows if r["condition"] == "S"}
    pert = [r for r in rows if r["condition"] != "S"]
    assert np.isclose(rc.within_task_gap(S, pert, n_boot=10)["estimate"][0], .05, atol=.01)


def test_overlap_band_trim_drops_a_lone_outlier():
    ok = [row(0, f"d{i}", "P_ok", 1, .5, .01 * i) for i in range(1, 31)] + [row(0, "x", "P_ok", 1, .5, 2.0)]
    fa = ([row(0, f"d{i}", "F", 1, 1.0, .1 + .01 * i) for i in range(1, 31)]
          + [row(0, f"e{i}", "F", 1, 1.0, 1.0 + .1 * i) for i in range(1, 7)])
    plain = rc.overlap_band(ok + fa, 3, 0.0)
    trimmed = rc.overlap_band(ok + fa, 3, .05)
    assert plain[1] > 1.0 and trimmed[1] < .35


def test_state_table_accounts_for_task_scale():
    recs = []
    for t, (scale, shift) in enumerate(((1.0, 100.0), (1.0, 0.0), (1.0, -100.0))):
        for i in range(6):
            # Task means fall as multiples rise across tasks; within a task y rises with the multiple.
            for m in np.array((.5, 1.0, 2.0, 4.0)) * (t + 1):
                recs.append({"task_id": t, "demo": f"d{i}", "multiple": float(m), "y": scale * m + shift})
    out = rc.state_table(recs, "y", n_boot=20)
    assert np.isclose(out["rho_within_task"], 1.0)
    assert out["rho_pooled_no_task_adjustment"] < 0
    assert out["r2_task_only"] > .9 and out["r2_task_plus_logmult"] > out["r2_task_only"]
    assert np.isclose(out["pearson_within_task_logmult"],
                      np.corrcoef(*[np.array(a) for a in _demeaned(recs)])[0, 1])


def _demeaned(recs):
    by = {}
    for r in recs:
        by.setdefault(r["task_id"], []).append(r)
    x, y = [], []
    for rs in by.values():
        lx = np.log([r["multiple"] for r in rs])
        ys = np.array([r["y"] for r in rs])
        x += list(lx - lx.mean())
        y += list(ys - ys.mean())
    return x, y


def test_state_table_uses_the_requested_bootstrap_count(monkeypatch):
    calls = []
    real = rc.within_group_rank_corr
    monkeypatch.setattr(rc, "within_group_rank_corr", lambda *a: calls.append(1) or real(*a))
    recs = [{"task_id": 0, "demo": f"d{i}", "multiple": m, "y": m * (1 + i)}
            for i in range(6) for m in (.5, 1.0, 2.0)]
    rc.state_table(recs, "y", n_boot=7)
    assert len(calls) == 7 + 2  # the replicates, plus the two point estimates


def test_split_half_screens_on_one_half_only(monkeypatch):
    rows = {"good": toy(), "bad": [dict(r, score=.5) for r in toy()]}
    cells = {j: rc.Cell(r) for j, r in rows.items()}
    universe = sorted({k for c in cells.values() for k in c.keys})
    screened, measured = [], []
    real_auroc, real_gap = rc.Band.auroc, rc.Bound.gap
    in_gap = [False]

    def auroc(self, w):
        if not in_gap[0]:
            screened.append(w.copy())
        return real_auroc(self, w)

    def gap(self, w, est="auroc"):
        measured.append(w.copy())
        in_gap[0] = True
        out = real_gap(self, w, est)
        in_gap[0] = False
        return out

    monkeypatch.setattr(rc.Band, "auroc", auroc)
    monkeypatch.setattr(rc.Bound, "gap", gap)
    out = rc.split_half(cells, {j: rc.selection_arrays(r) for j, r in rows.items()},
                        lambda k: k[0], universe, n_splits=5)
    assert out["n_evaluations"] == 10
    assert out["judge_pass_rate"]["bad"] == 0.0  # constant scores: gross AUROC 0.5
    assert out["judge_pass_rate"]["good"] == 1.0
    # Two judges screened per evaluation, one judge (the passer) measured.
    assert len(screened) == 20 and len(measured) == 10
    for i, m in enumerate(measured):
        for s in screened[2 * i: 2 * i + 2]:
            assert ((s + m) == 1).all() and s.sum() == len(universe) // 2


def test_pool_classes_and_win_on_a_small_task():
    ok = np.array([True, True, False, False, False])
    band = np.array(["S", "S", "near", "gross", "other"])
    import itertools
    triples = np.array(list(itertools.combinations(range(5), 3)))
    n_s, masks = rc.pool_classes(ok, band, triples)
    names = {tuple(t): i for i, t in enumerate(map(tuple, triples))}
    assert masks["hard"][names[(0, 1, 2)]] and not masks["easy"][names[(0, 1, 2)]]
    assert masks["easy"][names[(0, 1, 3)]] and not masks["hard"][names[(0, 1, 3)]]
    assert not masks["easy"][names[(0, 1, 4)]] and not masks["hard"][names[(0, 1, 4)]]  # "other" failure
    assert not masks["hard"][names[(0, 2, 3)]] and masks["any_near"][names[(0, 2, 3)]]
    assert not masks["any_near"][names[(0, 2, 4)]]
    assert not masks["easy"][names[(2, 3, 4)]]  # no success at all: no decision to make
    assert n_s[names[(0, 1, 2)]] == 2


def test_within_strata_contrast_holds_task_fixed():
    # Task 0's pools are easy for the judge in both classes; task 1's are hard in both.
    # Pooling would confound the classes with task; within strata there is no drop.
    cells = {(0, "easy", 1): (90.0, 100.0), (0, "hard", 1): (9.0, 10.0),
             (1, "easy", 1): (4.0, 10.0), (1, "hard", 1): (40.0, 100.0)}
    strata = rc.stratum_weights(cells, "hard", ns=(1,))
    e, h = rc.within_strata_contrast(cells, strata, "hard")
    assert np.isclose(e, h)
    # A stratum empty on one side in a replicate leaves both sides.
    cells[(1, "hard", 1)] = (0.0, 0.0)
    e, h = rc.within_strata_contrast(cells, strata, "hard")
    assert np.isclose(e, .9 - 1 / 3) and np.isclose(h, .9 - 1 / 3)


def test_identical_rollouts_drops_moved_or_relabelled_rows():
    a = [dict(row(0, "d", "F", .1, 1.0, .05), traj_id="same"),
         dict(row(0, "d", "F", .1, 1.0, .05), traj_id="moved"),
         dict(row(0, "d", "F", .1, 1.0, .05), traj_id="flipped"),
         dict(row(0, "d", "F", .1, 1.0, None), traj_id="no_offset"),
         dict(row(0, "d", "F", .1, 1.0, .05), traj_id="only_a")]
    b = [dict(row(0, "d", "F", .2, 1.0, .0505), traj_id="same"),
         dict(row(0, "d", "F", .2, 1.0, .07), traj_id="moved"),
         dict(row(0, "d", "P_ok", .2, 1.0, .05), traj_id="flipped"),
         dict(row(0, "d", "F", .2, 1.0, None), traj_id="no_offset")]
    ia, ib, n_same, n_shared = rc.identical_rollouts(a, b)
    assert {r["traj_id"] for r in ia} == {r["traj_id"] for r in ib} == {"same", "no_offset"}
    assert n_same == 2 and n_shared == 4


def test_paired_penalty_ci_brackets_a_known_shift():
    a, b = [], []
    rng = np.random.default_rng(0)
    for i in range(30):
        d = f"d{i}"
        for rows, extra in ((a, .1), (b, 0.0)):
            rows += [row(0, d, "S", 1.0), row(0, d, "P_ok", 1.0 - extra - rng.normal(.1, .01), .5)]
    lo, hi = rc.paired_penalty_ci(a, b, 200)
    drop = lambda rows: np.mean([1.0 - r["score"] for r in rows if r["condition"] == "P_ok"])  # noqa: E731
    assert lo < drop(a) - drop(b) < hi and .08 < lo and hi < .12


def _vis_row(task, demo, cond, mult, score, traj):
    return {"task_id": task, "demo": demo, "condition": cond, "boundary_multiple": mult,
            "score": score, "traj_id": traj}


def test_matched_gap_is_zero_when_score_follows_visible_change_alone():
    # Gross failures change the image more, and the score depends only on that change:
    # the raw gap is large, and between failures with a similar change it is zero.
    rows, px = [], {}
    for task in range(3):
        for d in range(8):
            demo = f"demo_{d}"
            rows.append(_vis_row(task, demo, "S", 0.0, 1.0 + 0.001 * d, f"{demo}_S"))
            for i, (mult, shift) in enumerate([(1.0, 6.0), (1.15, 25.0), (1.35, 6.0),
                                               (2.5, 25.0), (2.5, 6.0), (4.0, 25.0), (4.0, 25.0)]):
                traj = f"{demo}_{i}"
                rows.append(_vis_row(task, demo, "F", mult, -shift, traj))
                px[(task, demo, traj)] = {"obj_shift_px": shift}
    # Scores are below every success, so both bands score 1 and nothing separates them.
    keys = sorted({rc.key(r) for r in rows})
    index = {k: i for i, k in enumerate(keys)}
    out = rc.matched_gap({"j": rc.visible_strata(rows, px, "obj_shift_px")}, index, n_boot=20)
    assert abs(out["mean_gap"]) < 1e-9


def test_matched_gap_finds_a_gap_that_visible_change_cannot_explain():
    # Same visible change in both bands, but only gross failures score below the successes.
    rows, px = [], {}
    for task in range(3):
        for d in range(8):
            demo = f"demo_{d}"
            rows.append(_vis_row(task, demo, "S", 0.0, 0.5 + 0.001 * d, f"{demo}_S"))
            for i, mult in enumerate([1.0, 1.15, 1.35, 2.5, 2.5, 4.0]):
                traj = f"{demo}_{i}"
                score = 1.0 if mult <= 1.35 else 0.0
                rows.append(_vis_row(task, demo, "F", mult, score, traj))
                px[(task, demo, traj)] = {"obj_shift_px": 12.0}
    keys = sorted({rc.key(r) for r in rows})
    index = {k: i for i, k in enumerate(keys)}
    out = rc.matched_gap({"j": rc.visible_strata(rows, px, "obj_shift_px")}, index, n_boot=20)
    assert out["mean_gap"] == 1.0
    assert out["n_strata"] == 3


def test_matched_gap_keeps_every_resample_when_a_small_stratum_empties():
    # Task 0 has plenty of rollouts; task 1's stratum rests on three failures per band from
    # one instance each, so most resamples empty it. Those resamples must still count.
    rows, px = [], {}
    for d in range(30):
        demo = f"demo_{d}"
        rows.append(_vis_row(0, demo, "S", 0.0, 0.5, f"{demo}_S"))
        for i, mult in enumerate([1.0, 2.5]):
            traj = f"{demo}_{i}"
            rows.append(_vis_row(0, demo, "F", mult, 1.0 if mult == 1.0 else 0.0, traj))
            px[(0, demo, traj)] = {"obj_shift_px": 12.0}
    for d, mult in enumerate([1.0, 1.15, 1.35, 2.5, 2.5, 4.0]):
        demo = f"small_{d}"
        rows.append(_vis_row(1, demo, "S", 0.0, 0.5, f"{demo}_S"))
        rows.append(_vis_row(1, demo, "F", mult, 0.7, f"{demo}_f"))
        px[(1, demo, f"{demo}_f")] = {"obj_shift_px": 12.0}
    keys = sorted({rc.key(r) for r in rows})
    index = {k: i for i, k in enumerate(keys)}
    out = rc.matched_gap({"j": rc.visible_strata(rows, px, "obj_shift_px")}, index, n_boot=400)
    # Task 0's gap is 1 and task 1's is 0, so an interval from filled-only resamples would sit
    # below 1 throughout, while resamples that emptied task 1 reach exactly 1.
    assert out["n_strata"] == 2
    assert abs(out["ci"][1] - 1.0) < 1e-9
    assert out["n_near_used"] == 33 and out["n_gross_used"] == 33


def test_visible_strata_can_take_other_bin_edges():
    rows = [_vis_row(0, "demo_0", "S", 0.0, 1.0, "s"), _vis_row(0, "demo_0", "F", 1.0, 0.0, "a")]
    px = {(0, "demo_0", "a"): {"obj_shift_px": 7.0}}
    assert list(rc.visible_strata(rows, px, "obj_shift_px")) == [(0, 1)]
    assert list(rc.visible_strata(rows, px, "obj_shift_px", (0, 15, np.inf))) == [(0, 0)]


def test_visible_strata_skips_rollouts_with_no_measure():
    rows = [_vis_row(0, "demo_0", "S", 0.0, 1.0, "s"), _vis_row(0, "demo_0", "F", 1.0, 0.0, "a"),
            _vis_row(0, "demo_0", "F", 2.5, 0.0, "b")]
    px = {(0, "demo_0", "a"): {"obj_shift_px": 7.0}, (0, "demo_0", "b"): {}}
    strata = rc.visible_strata(rows, px, "obj_shift_px")
    assert list(strata) == [(0, 1)]
    assert [r["traj_id"] for r in strata[(0, 1)]] == ["s", "a"]


class _FakeModel:
    def __init__(self):
        self.body_pos = np.zeros((2, 3))
        self.body_quat = np.zeros((2, 4))


class _FakeEnv:
    """Resets move the fixtures, as LIBERO's do, and the outcome depends on where they are."""

    def __init__(self):
        self.env = type("E", (), {"sim": type("S", (), {"model": _FakeModel()})()})()
        self.rng = np.random.default_rng(0)
        self.seeds = []

    def seed(self, s):
        self.seeds.append(s)
        self.rng = np.random.default_rng(s)

    def reset(self):
        self.env.sim.model.body_pos[:] = self.rng.uniform(-1, 1, (2, 3))
        self.env.sim.model.body_quat[:] = self.rng.uniform(-1, 1, (2, 4))

    def set_init_state(self, _):
        return {}

    def step(self, _):
        return {"robot0_eef_pos": self.env.sim.model.body_pos[0].copy()}, 0.0, False, {}

    def check_success(self):
        return bool(self.env.sim.model.body_pos[0, 0] > 0)


def _harness(monkeypatch):
    from nearmiss.envs.libero import LiberoHarness

    h = LiberoHarness.__new__(LiberoHarness)
    h.camera, h.image_size = "agentview", 8
    h.freeze_scene, h._frozen, h._scene_seed = False, None, 0
    env = _FakeEnv()
    monkeypatch.setattr(h, "_make_env", lambda _task: env, raising=False)
    monkeypatch.setattr(h, "object_positions", lambda: {}, raising=False)
    return h, env


def test_replay_without_a_held_scene_never_seeds_and_moves_the_fixtures(monkeypatch):
    h, env = _harness(monkeypatch)
    paths = [h.replay(0, None, np.zeros((2, 7)), render=False).ee_path[0].copy() for _ in range(2)]
    assert env.seeds == []
    assert not np.array_equal(paths[0], paths[1])


def test_held_scene_repeats_exactly_until_a_new_scene_is_asked_for(monkeypatch):
    h, env = _harness(monkeypatch)
    h.freeze_scene = True
    h.new_scene()
    a = h.replay(0, None, np.zeros((2, 7)), render=False).ee_path.copy()
    b = h.replay(0, None, np.zeros((2, 7)), render=False).ee_path.copy()
    assert np.array_equal(a, b)
    h.new_scene()
    c = h.replay(0, None, np.zeros((2, 7)), render=False).ee_path.copy()
    assert not np.array_equal(a, c)
    assert env.seeds == [1, 1, 2]


class _PassThroughEnv(_FakeEnv):
    """The predicate holds only at the given steps; `final` is what it reads after the last action."""

    def __init__(self, true_at, final, settled=None):
        super().__init__()
        self.true_at, self.final, self.settled, self.t = set(true_at), final, settled, -1

    def step(self, a):
        self.t += 1
        obs, reward, _, info = super().step(a)
        return obs, reward, self.t in self.true_at, info

    def check_success(self):
        return self.settled if (self.settled is not None and self.t >= self.n_actions) else self.final


def _pass_through_harness(monkeypatch, env):
    from nearmiss.envs.libero import LiberoHarness

    h = LiberoHarness.__new__(LiberoHarness)
    h.freeze_scene, h._frozen, h._scene_seed, h.camera, h.image_size = False, None, 0, "agentview", 8
    monkeypatch.setattr(h, "_make_env", lambda task_id: env)
    monkeypatch.setattr(h, "object_positions", lambda: {})
    return h


def test_a_rollout_that_only_passes_through_the_goal_is_a_success_only_by_the_any_step_rule(monkeypatch):
    env = _PassThroughEnv(true_at=[1, 2], final=False)
    env.n_actions = 4
    r = _pass_through_harness(monkeypatch, env).replay(0, None, np.zeros((4, 7)), render=False)
    assert r.success is True and r.success_final is False and r.success_settled is None
    assert r.success_steps == [1, 2]


def test_a_rollout_that_ends_in_success_is_a_success_by_both_rules(monkeypatch):
    env = _PassThroughEnv(true_at=[3], final=True)
    env.n_actions = 4
    r = _pass_through_harness(monkeypatch, env).replay(0, None, np.zeros((4, 7)), render=False)
    assert r.success is True and r.success_final is True


def test_a_rollout_that_never_reaches_the_goal_fails_both_ways_and_the_idle_tail_is_reported_apart(monkeypatch):
    env = _PassThroughEnv(true_at=[], final=False, settled=True)
    env.n_actions = 4
    r = _pass_through_harness(monkeypatch, env).replay(0, None, np.zeros((4, 7)), render=False, settle_steps=2)
    assert r.success is False and r.success_final is False and r.success_settled is True
    assert env.t == 5  # four actions and two idle steps


def test_final_state_labels_find_the_boundary_where_rollouts_stop_ending_in_success():
    """Any-step success lasts to a push of .5 here; final-state success stops at .2."""
    from types import SimpleNamespace

    from nearmiss.boundary import PERTURB_SPECS, FinalStateLabels, find_boundary

    class H:
        def replay(self, task_id, init_state, push, render=True):
            final, any_step = push < .2, push < .5
            return SimpleNamespace(success=any_step, success_final=final, success_steps=[1] if any_step else [])

    spec = {**PERTURB_SPECS["terminal_offset"], "apply": lambda rollout, m: m}
    demo, base = SimpleNamespace(actions=None, init_state=None), SimpleNamespace(ee_path=None)
    any_b = find_boundary(H(), 0, demo, base, spec, iters=10)
    final_b = find_boundary(FinalStateLabels(H()), 0, demo, base, spec, iters=10)
    assert abs(any_b - .5) < .01 and abs(final_b - .2) < .01


def test_settled_labels_ask_for_the_idle_tail_and_read_the_predicate_after_it():
    from types import SimpleNamespace

    from nearmiss.boundary import PERTURB_SPECS, SettledLabels, find_boundary

    class H:
        tails = []

        def replay(self, task_id, init_state, push, render=True, settle_steps=0):
            self.tails.append(settle_steps)
            # Still falling at the last step up to .4, and it lands in the goal up to .3.
            return SimpleNamespace(success=push < .2, success_final=push < .2,
                                   success_settled=push < .3 if settle_steps else None)

    spec = {**PERTURB_SPECS["terminal_offset"], "apply": lambda rollout, m: m}
    demo, base = SimpleNamespace(actions=None, init_state=None), SimpleNamespace(ee_path=None)
    b = find_boundary(SettledLabels(H(), 25), 0, demo, base, spec, iters=10)
    assert abs(b - .3) < .01
    assert set(H.tails) == {25}


def test_a_scene_seed_can_be_given_so_instances_dont_share_layouts(monkeypatch):
    h, env = _harness(monkeypatch)
    h.freeze_scene = True
    h.new_scene(5003)
    h.replay(0, None, np.zeros((2, 7)), render=False)
    h.new_scene()
    h.replay(0, None, np.zeros((2, 7)), render=False)
    assert env.seeds == [5003, 5004]


def test_fine_tuning_scores_are_relabelled_only_when_a_label_reading_is_chosen(monkeypatch):
    rows = [{"traj_id": "s", "task_id": 1, "demo": "demo_0", "condition": "S", "boundary_multiple": 0.0,
             "success": True, "score": .9},
            {"traj_id": "p", "task_id": 1, "demo": "demo_0", "condition": "P_ok", "boundary_multiple": .75,
             "success": True, "score": .8},
            {"traj_id": "f", "task_id": 1, "demo": "demo_0", "condition": "F", "boundary_multiple": 1.0,
             "success": False, "score": .1}]
    base = {"any_step": True, "settled": True, "offset_m": None, "stored_offset_m": None,
            "magnitude": .1, "boundary_final": .1}
    replays = {"s": {**base, "stored_success": True, "final": True},
               # carried through the goal and left: a success only on the any-step reading
               "p": {**base, "stored_success": True, "final": False},
               "f": {**base, "stored_success": False, "any_step": False, "final": False, "settled": False}}
    monkeypatch.setattr(rc, "pool_replays", lambda pool: replays)
    monkeypatch.setattr(rc, "LABELS", None)
    assert rc.relabel_repair(rows, "libero_10_r2") is rows
    monkeypatch.setattr(rc, "LABELS", "final")
    new = {r["traj_id"]: r for r in rc.relabel_repair(rows, "libero_10_r2")}
    assert new["p"]["condition"] == "F" and new["p"]["boundary_multiple"] == 1.0
    assert new["f"]["boundary_multiple"] == round(1.0 / .75, 6)
    assert [r["score"] for r in rows] == [.9, .8, .1] and rows[1]["condition"] == "P_ok"


# --- the held-scene sweep under each reading, against the pool's boundary


def test_the_agreed_reading_keeps_only_points_where_final_and_settled_agree():
    r = {"magnitudes": [.1, .2, .3, .4], "success_any_step": [1, 1, 1, 0],
         "success_final": [1, 1, 0, 0], "success_settled": [1, 0, 0, 1]}
    m, ok = rc.grid_under(r, "agreed")
    assert m.tolist() == [.1, .3] and ok.tolist() == [True, False]
    assert rc.grid_under(r, "any_step")[1].tolist() == [True, True, True, False]
    assert rc.grid_under(r, "settled")[1].tolist() == [True, False, False, True]


def sweep(first, step=.005, top=1.0):
    m = np.round(np.arange(step, top, step), 6)
    ok = (m < first).astype(int).tolist()
    return {"magnitudes": m.tolist(), "success_final": ok, "success_settled": ok, "success_any_step": ok}


def test_a_sweep_is_measured_against_the_boundary_the_scored_rollouts_were_pushed_by():
    fails = [(1.0, 1.0), (1.35, 1.35), (2.5, 2.5)]
    s = rc.sweep_under(sweep(.5), "final", (.5, 1.0), fails)
    assert s["monotone"] and s["first_over_b"] == 1.0 and s["first_within_bracket"]
    assert (s["near_kept_first"], s["gross_kept_first"], s["n_near"], s["n_gross"]) == (2, 1, 2, 1)
    # The sweep fails first well below the pool's b: the rendered near failures sit further out than they say.
    s = rc.sweep_under(sweep(.3), "final", (.5, 1.0), fails)
    assert s["first_over_b"] == .3 / .5 and not s["first_within_bracket"]
    assert (s["near_kept_first"], s["near_below_first"], s["near_to_gross_first"]) == (0, 0, 0)
    assert s["gross_kept_first"] == 1


def test_a_rebased_pool_is_measured_against_its_new_first_failure():
    # Rung 0.75 of b = .5 became the first failure, so the pool divides by .375; a stored 1.0 is now 1.333.
    s = rc.sweep_under(sweep(.375), "final", (.5, .75), [(1.0, round(1 / .75, 6))])
    assert abs(s["first_over_b"] - 1) < .02 and s["first_within_bracket"] and s["near_kept_first"] == 1


def test_a_reference_within_the_bisections_resolution_leaves_the_pools_multiple_exactly():
    # Re-expressed by division, 1.35 * .5 / .505 would still be near; 2.5 must stay exactly 2.5, not 2.4999...
    s = rc.sweep_under(sweep(.505), "final", (.5, 1.0), [(2.5, 2.5)])
    assert s["first_within_bracket"] and s["gross_kept_first"] == 1


def test_repeat_checks_count_agreement_and_whether_they_sit_next_to_an_outcome_change():
    r = {"magnitudes": [.1, .2, .3, .4], "success_any_step": [1, 1, 0, 0],
         "success_final": [1, 1, 0, 0], "success_settled": [1, 1, 0, 0],
         "repeat_check": [{"m": .2, "sweep": 1, "again": 1, "sweep_final": 1, "again_final": 1,
                           "sweep_settled": 1, "again_settled": 1},
                          {"m": .4, "sweep": 0, "again": 1, "sweep_final": 0, "again_final": 0,
                           "sweep_settled": 0, "again_settled": 1}]}
    assert rc.repeat_under(r, "any_step") == [(True, True), (False, False)]
    assert rc.repeat_under(r, "final") == [(True, True), (True, False)]
    assert rc.repeat_under(r, "agreed") == [(True, True), (False, False)]
