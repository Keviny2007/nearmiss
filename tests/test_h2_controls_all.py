"""Known-answer tests for the all-judge still-successful control sweep.

The control asks one question: does a judge dock a trajectory that moved the
object but left the predicate satisfied? So the tests are built as the two
simulated judges that must be told apart, with the answers planted:

  * a PREDICATE READER, whose score depends only on whether the predicate broke.
    Its still-successful controls are scored exactly like its unperturbed
    successes, so the true control effect is ZERO and the sweep must report zero
    with an interval covering it. This is the null that matters --- an estimator
    that reports a penalty here would make every number in the paper's §5
    meaningless, and this project has caught estimators doing exactly that.
  * a PURE APPEARANCE READER, whose score depends only on displacement. Its true
    control effect is the planted slope times the mean displacement of the
    controls, computable in closed form, and the sweep must recover it.

Plus the failure modes specific to running this across five suites rather than
one: a judge that is at chance must be screened out rather than pooled in, null
`target_offset_m` (goals that are not placements) must not crash or silently
distort anything, and the pooled bootstrap must treat instances --- not rows, and
not judges' repeated views of the same instances --- as the independent unit.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def hc():
    spec = importlib.util.spec_from_file_location("hcx", ROOT / "scripts" / "analyze" / "h2_controls_all.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


MULTS = [0.25, 0.5, 0.75, 1.0, 1.15, 1.35, 1.7, 2.5, 4.0]
S_OFFSET_CM = 0.5

PREDICATE_READER = lambda off, failed: 0.9 - 0.6 * failed
APPEARANCE_SLOPE = 0.06
APPEARANCE_READER = lambda off, failed: 0.9 - APPEARANCE_SLOPE * off
BOTH = lambda off, failed: 0.9 - 0.3 * failed - 0.03 * off


def make_rows(model, n_inst=30, seed=0, noise=0.01, drop_offsets=False):
    """One simulated suite. `model(offset_cm, failed) -> score`.

    Measured displacement is deliberately noisy around boundary x multiplier:
    the controller does not land the object precisely, so the conditions overlap
    in displacement. Without that overlap there would be no common support and
    the matched comparison could not be tested at all.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_inst):
        boundary_cm = rng.uniform(2.5, 3.5)
        rows.append({"traj_id": f"t0_demo_{i}_S", "task_id": 0, "task": "sim", "demo": f"demo_{i}",
                     "condition": "S", "boundary_multiple": 0.0,
                     "target_offset_m": None if drop_offsets else S_OFFSET_CM / 100.0,
                     "success": True,
                     "score": float(model(S_OFFSET_CM, 0.0) + rng.normal(0, noise))})
        for m in MULTS:
            off = boundary_cm * m * (1.0 + rng.normal(0, 0.18))
            failed = 1.0 if m >= 1.0 else 0.0
            rows.append({"traj_id": f"t0_demo_{i}_x{m}", "task_id": 0, "task": "sim",
                         "demo": f"demo_{i}", "condition": "F" if failed else "P_ok",
                         "boundary_multiple": m,
                         "target_offset_m": None if drop_offsets else off / 100.0,
                         "success": not failed,
                         "score": float(model(off, failed) + rng.normal(0, noise))})
    return rows


def planted_control_effect(rows, slope):
    """Closed-form truth for an appearance reader: slope x extra displacement.

    Derived from the generative model and the realised offsets, not from any
    function under test.
    """
    ok = [r["target_offset_m"] * 100 for r in rows if r["condition"] == "P_ok"]
    return slope * (float(np.mean(ok)) - S_OFFSET_CM)


def write_suite(tmp_path, suite, judge_rows):
    """Lay a simulated suite out the way the real score cache is laid out."""
    d = tmp_path / suite
    d.mkdir(parents=True, exist_ok=True)
    for judge, rows in judge_rows.items():
        (d / f"scores_{judge}.json").write_text(json.dumps(rows))
    return (suite, str(d))


def prep(m, rows):
    S = {(r["task_id"], r["demo"]): r for r in rows if r["condition"] == "S"}
    per = [r for r in rows if r["condition"] in ("F", "P_ok")]
    return S, per


# ------------------------------------------------------------------ the answers
class TestKnownAnswers:
    def test_predicate_reader_shows_no_control_effect(self):
        """THE NULL. A judge that reads the predicate perfectly scores its
        still-successful controls exactly as it scores unperturbed success."""
        m = hc()
        rows = make_rows(PREDICATE_READER, noise=0.002)
        pt, lo, hi = m.control_effect(*prep(m, rows), n_boot=400)
        assert abs(pt) < 0.005, f"planted zero, recovered {pt:+.4f}"
        assert lo < 0 < hi, "the interval must cover the planted zero"

    def test_the_null_is_calibrated_not_just_lucky(self):
        """One draw from the null can miss by chance; a biased estimator misses
        systematically. Over twenty independent simulated predicate readers the
        effects must centre on zero and the intervals must cover it at close to
        the nominal rate --- if the sweep manufactured even a hundredth of a
        point of penalty, every positive cell in the paper would be suspect."""
        m = hc()
        pts, covered = [], 0
        for seed in range(20):
            rows = make_rows(PREDICATE_READER, seed=seed)
            pt, lo, hi = m.control_effect(*prep(m, rows), n_boot=300, seed=seed)
            pts.append(pt)
            covered += lo <= 0 <= hi
        assert abs(float(np.mean(pts))) < 0.003, f"mean of nulls {np.mean(pts):+.4f}"
        assert covered >= 17, f"only {covered}/20 intervals covered the planted zero"

    def test_appearance_reader_control_effect_is_recovered(self):
        m = hc()
        rows = make_rows(APPEARANCE_READER)
        truth = planted_control_effect(rows, APPEARANCE_SLOPE)
        pt, lo, hi = m.control_effect(*prep(m, rows), n_boot=400)
        assert truth > 0.03, "sanity: the simulation must plant a visible effect"
        assert pt == pytest.approx(truth, abs=0.01), f"planted {truth:+.4f}, recovered {pt:+.4f}"
        assert lo > 0, "a clear planted effect must produce a CI excluding zero"

    def test_effect_scales_with_the_planted_slope(self):
        """Doubling how hard the judge charges per centimetre must double the
        recovered effect. Guards against an estimator that reports the right
        sign for the wrong reason."""
        m = hc()
        out = []
        for slope in (0.03, 0.06):
            rows = make_rows(lambda off, failed, k=slope: 0.9 - k * off)
            out.append(m.control_effect(*prep(m, rows), n_boot=200)[0])
        assert out[1] == pytest.approx(2 * out[0], rel=0.15)

    def test_mixture_still_shows_a_control_effect(self):
        """A judge that reads both still charges for cost-free displacement."""
        m = hc()
        rows = make_rows(BOTH)
        pt, lo, _ = m.control_effect(*prep(m, rows), n_boot=400)
        assert pt > 0 and lo > 0

    def test_a_judge_that_rewards_displacement_reports_negative(self):
        """The estimator must be able to report the opposite sign. If it cannot,
        a wall of positive cells means nothing."""
        m = hc()
        rows = make_rows(lambda off, failed: 0.5 + 0.06 * off)
        pt, _, hi = m.control_effect(*prep(m, rows), n_boot=400)
        assert pt < 0 and hi < 0


class TestMatchedGap:
    """The secondary estimator, and the confound it exists to defeat."""

    def test_appearance_reader_shows_no_gap_at_matched_displacement(self):
        m = hc()
        rows = make_rows(APPEARANCE_READER)
        res = m.matched_gap(*prep(m, rows), n_boot=300)
        assert res is not None
        assert res["estimate"][0] == pytest.approx(0.0, abs=0.02)

    def test_predicate_reader_shows_a_gap_at_matched_displacement(self):
        m = hc()
        rows = make_rows(PREDICATE_READER)
        res = m.matched_gap(*prep(m, rows), n_boot=300)
        assert res["estimate"][0] > 0.3

    def test_none_when_support_is_disjoint(self):
        """Disjoint support must be refused, not extrapolated across."""
        m = hc()
        rows = []
        for r in make_rows(APPEARANCE_READER):
            if r["condition"] == "P_ok":
                r = {**r, "target_offset_m": 0.01}
            elif r["condition"] == "F":
                r = {**r, "target_offset_m": 0.20}
            rows.append(r)
        assert m.matched_gap(*prep(m, rows), n_boot=50) is None


class TestMissingDisplacement:
    """Goals that are not placements have no `target_offset_m`. Three suites are
    partly like this and the single-suite run never met it."""

    def test_control_effect_is_unaffected_by_missing_offsets(self):
        m = hc()
        rows = make_rows(APPEARANCE_READER)
        blind = [{**r, "target_offset_m": None} for r in rows]
        a = m.control_effect(*prep(m, rows), n_boot=200)[0]
        b = m.control_effect(*prep(m, blind), n_boot=200)[0]
        assert a == pytest.approx(b, abs=1e-12), "the control never uses displacement"

    def test_displacement_estimators_skip_rather_than_crash(self):
        m = hc()
        rows = make_rows(APPEARANCE_READER, drop_offsets=True)
        S, per = prep(m, rows)
        assert m.matched_gap(S, per, n_boot=50) is None
        assert m.drop_vs_displacement(S, per) is None

    def test_partial_coverage_uses_only_measurable_rows(self):
        m = hc()
        rows = make_rows(APPEARANCE_READER, n_inst=40)
        half = [{**r, "target_offset_m": None} if i % 2 else r for i, r in enumerate(rows)]
        S, per = prep(m, half)
        d = m.drop_vs_displacement(S, per)
        assert d is not None and d["n"] < sum(1 for r in per if r["condition"] == "P_ok")
        assert d["slope_per_cm"] > 0, "an appearance reader charges per centimetre"


class TestFunctionalScreen:
    def test_at_chance_judges_are_excluded_and_the_list_is_computed(self, tmp_path):
        m = hc()
        rng = np.random.default_rng(7)
        rows_ok = make_rows(BOTH, seed=1)
        rows_chance = [{**r, "score": float(rng.uniform())} for r in make_rows(BOTH, seed=2)]
        suite = write_suite(tmp_path, "libero_spatial",
                            {"good": rows_ok, "coinflip": rows_chance})
        keep, aurocs = m.functional_judges(judges=["good", "coinflip"],
                                           screen_suites=["libero_spatial"], suites=[suite])
        assert keep == ["good"]
        assert set(aurocs) == {"good", "coinflip"}
        assert aurocs["good"] >= m.tv.FUNCTIONAL_MIN > aurocs["coinflip"]

    def test_threshold_comes_from_task_variance(self):
        m = hc()
        assert m.tv.FUNCTIONAL_MIN == 0.55
        assert "roboreward8b" in m.JUDGES  # pool is imported, not restated


class TestReuseNotReimplementation:
    """The estimators must be h2_experiment's. A local copy that drifts from the
    audited one is the exact failure this project keeps hitting."""

    def test_h2_module_is_the_real_file(self):
        m = hc()
        assert Path(m.h2.__file__).resolve() == (ROOT / "scripts" / "analyze" / "h2_experiment.py").resolve()

    def test_control_effect_delegates_to_ok_penalty(self, monkeypatch):
        m = hc()
        called = []
        monkeypatch.setattr(m.h2, "ok_penalty", lambda rows, S: called.append(1) or 0.5)
        pt, lo, hi = m.control_effect(*prep(m, make_rows(BOTH, n_inst=5)), n_boot=5)
        assert called, "control_effect must call h2.ok_penalty"
        assert pt == 0.5

    def test_matched_gap_delegates_to_the_common_support_pair(self, monkeypatch):
        m = hc()
        seen = []
        monkeypatch.setattr(m.h2, "common_support", lambda rows, **k: seen.append("band") or (0.0, 1.0))
        monkeypatch.setattr(m.h2, "matched_support_gap",
                            lambda rows, S, band: seen.append("gap") or 0.25)
        res = m.matched_gap(*prep(m, make_rows(BOTH, n_inst=5)), n_boot=5)
        assert "band" in seen and "gap" in seen
        assert res["estimate"][0] == 0.25


class TestPooling:
    def test_pooled_recovers_the_planted_effect(self, tmp_path):
        m = hc()
        cells, truths = {}, []
        for si, suite in enumerate(["s1", "s2"]):
            for ji, judge in enumerate(["j1", "j2"]):
                rows = make_rows(APPEARANCE_READER, seed=10 * si + ji)
                truths.append(planted_control_effect(rows, APPEARANCE_SLOPE))
                S, per = prep(m, rows)
                cells[(judge, suite)] = {"S": S, "perturbed": per}
        res = m.pooled(cells, n_boot=300, clusters={})
        pt, lo, hi = res["estimate"]
        assert pt == pytest.approx(float(np.mean(truths)), abs=0.01)
        assert lo > 0 and res["n_cells"] == 4

    def test_pooled_null_covers_zero(self, tmp_path):
        m = hc()
        cells = {}
        for si, suite in enumerate(["s1", "s2", "s3"]):
            for judge in ["j1", "j2"]:
                rows = make_rows(PREDICATE_READER, seed=100 + si * 5 + len(suite) + si)
                S, per = prep(m, rows)
                cells[(judge, suite)] = {"S": S, "perturbed": per}
        pt, lo, hi = m.pooled(cells, n_boot=300, clusters={})["estimate"]
        assert abs(pt) < 0.01 and lo < 0 < hi

    def test_shared_suites_are_one_bootstrap_cluster(self):
        """libero_10 and libero_10_trunc are the same 31 instances under two
        failure families; resampling them separately would double-count."""
        m = hc()
        cells = {}
        for suite in ["libero_10", "libero_10_trunc"]:
            rows = make_rows(APPEARANCE_READER, seed=3)
            S, per = prep(m, rows)
            cells[("j1", suite)] = {"S": S, "perturbed": per}
        grouped = m.pooled(cells, n_boot=20)
        split = m.pooled(cells, n_boot=20, clusters={})
        assert grouped["n_instance_clusters"] == 1
        assert split["n_instance_clusters"] == 2
        assert m.INSTANCE_CLUSTERS["libero_10"] == m.INSTANCE_CLUSTERS["libero_10_trunc"]

    def test_bootstrap_resamples_whole_instances(self):
        """Each instance contributes nine correlated rows. Resampling rows would
        treat them as independent and understate every interval reported."""
        m = hc()
        rows = make_rows(APPEARANCE_READER, n_inst=8)
        seen = []
        m.h2.bootstrap_over_instances([r for r in rows if r["condition"] != "S"],
                                      lambda rs: seen.append(len(rs)) or 0.0, n_boot=20)
        assert all(n % len(MULTS) == 0 for n in seen)

    def test_judges_share_one_instance_draw(self):
        """Seven judges scoring the same trajectories are seven views of one
        instance, not seven instances. If each judge were resampled
        independently their errors would average out and the pooled interval
        would collapse; with a shared draw it must not."""
        m = hc()
        cells = {}
        for judge in [f"j{i}" for i in range(6)]:
            rows = make_rows(APPEARANCE_READER, seed=3)  # identical trajectories
            S, per = prep(m, rows)
            cells[(judge, "s1")] = {"S": S, "perturbed": per}
        many = m.pooled(cells, n_boot=400, clusters={})
        one = m.pooled({("j0", "s1"): cells[("j0", "s1")]}, n_boot=400, clusters={})
        w_many = many["estimate"][2] - many["estimate"][1]
        w_one = one["estimate"][2] - one["estimate"][1]
        assert w_many == pytest.approx(w_one, rel=0.25), \
            "identical judges must not shrink the interval"


class TestSignCounts:
    def test_counts_both_directions_and_the_undecided(self):
        m = hc()
        res = {
            "a": {"control_effect": [0.03, 0.01, 0.05]},    # positive, CI excludes 0
            "b": {"control_effect": [0.01, -0.01, 0.03]},   # positive, CI covers 0
            "c": {"control_effect": [-0.02, -0.04, -0.01]}, # negative, CI excludes 0
            "d": {"control_effect": [-0.01, -0.03, 0.01]},  # negative, CI covers 0
        }
        c = m.sign_counts(res)
        assert c == {"n_cells": 4, "point_positive": 2, "point_negative": 2,
                     "ci_excludes_zero_positive": 1, "ci_excludes_zero_negative": 1,
                     "ci_includes_zero": 2}


class TestEndToEnd:
    def test_run_over_simulated_suites_separates_the_two_judges(self, tmp_path):
        """The whole sweep, on a cache where the answer is known per judge."""
        m = hc()
        suites = []
        for si, suite in enumerate(["libero_spatial", "libero_object"]):
            suites.append(write_suite(tmp_path, suite, {
                "reads_predicate": make_rows(PREDICATE_READER, seed=si, noise=0.002),
                "reads_pixels": make_rows(BOTH, seed=40 + si, noise=0.002),
            }))
        out = m.run(judges=["reads_predicate", "reads_pixels"], suites=suites,
                    n_boot=300, screen_suites=["libero_spatial", "libero_object"])
        assert set(out["functional_judges"]) == {"reads_predicate", "reads_pixels"}
        assert len(out["cells"]) == 4
        for (judge, _), r in out["cells"].items():
            pt, lo, hi = r["control_effect"]
            if judge == "reads_predicate":
                assert abs(pt) < 0.005 and lo < 0 < hi
            else:
                assert pt > 0 and lo > 0
            assert r["n_pok"] == 3 * 30 and r["n_instances"] == 30
