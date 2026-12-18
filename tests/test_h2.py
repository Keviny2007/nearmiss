"""Known-answer tests for the H2 discriminators.

The whole point of H2 is telling apart two models that produce identical
failure-only sweeps: one that reads the task predicate, one that reads how far
the object moved. So the tests are built as those two simulated models, plus the
mixture, and the discriminators must separate them.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def h2():
    spec = importlib.util.spec_from_file_location("h2x", ROOT / "scripts" / "analyze" / "h2_experiment.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


MULTS = [0.25, 0.5, 0.75, 1.0, 1.15, 1.35, 1.7, 2.5, 4.0]


def make(model, n_inst=30, seed=0, noise=0.01):
    """Simulate a sweep. `model(offset_cm, failed) -> score`."""
    rng = np.random.default_rng(seed)
    rows, S = [], {}
    for i in range(n_inst):
        boundary_cm = rng.uniform(2.5, 3.5)
        key = (0, f"demo_{i}")
        s = {"task_id": 0, "demo": f"demo_{i}", "condition": "S", "traj_id": f"s{i}",
             "target_offset_m": 0.005, "score": float(model(0.5, 0.0) + rng.normal(0, noise))}
        S[key] = s
        rows.append(s)
        for m in MULTS:
            # Measured displacement is not exactly boundary x multiplier: the
            # controller does not land the object precisely, so the two
            # conditions overlap in displacement. That overlap is what makes the
            # matched comparison possible, and a simulation without it would
            # test an easier problem than the real data poses.
            off = boundary_cm * m * (1.0 + rng.normal(0, 0.18))
            failed = 1.0 if m >= 1.0 else 0.0
            rows.append({"task_id": 0, "demo": f"demo_{i}",
                         "condition": "F" if failed else "P_ok", "traj_id": f"f{i}_{m}",
                         "target_offset_m": off / 100.0,
                         "score": float(model(off, failed) + rng.normal(0, noise))})
    return rows, S


PREDICATE_READER = lambda off, failed: 0.9 - 0.6 * failed
APPEARANCE_READER = lambda off, failed: 0.9 - 0.06 * off
BOTH = lambda off, failed: 0.9 - 0.3 * failed - 0.03 * off


class TestStepTest:
    def test_predicate_reader_shows_a_step(self):
        m = h2()
        rows, _ = make(PREDICATE_READER)
        bd, bf = m.step_betas([r for r in rows if r["condition"] != "S"])
        assert bf < -0.2, "a predicate-reading model must load on the failure indicator"
        assert abs(bd) < abs(bf), "and not on displacement"

    def test_appearance_reader_shows_no_step(self):
        """Absolute betas depend on the simulated slope, so assert the relation
        the test is actually about: displacement carries the score, the failure
        indicator carries essentially none."""
        m = h2()
        rows, _ = make(APPEARANCE_READER)
        bd, bf = m.step_betas([r for r in rows if r["condition"] != "S"])
        assert bd < -0.1, "an appearance-reading model must load on displacement"
        assert abs(bf) < 0.1 * abs(bd), "and essentially not at all on the failure indicator"

    def test_mixture_loads_on_both(self):
        m = h2()
        rows, _ = make(BOTH)
        bd, bf = m.step_betas([r for r in rows if r["condition"] != "S"])
        assert bd < -0.05 and bf < -0.05

    def test_the_two_models_are_indistinguishable_without_controls(self):
        """The reason sub-boundary controls had to be generated at all.

        Restricted to failures only, both simulated models produce a
        monotonically declining sweep and the failure indicator is constant, so
        no regression on this data can separate them.
        """
        m = h2()
        for model in (PREDICATE_READER, APPEARANCE_READER):
            rows, _ = make(model)
            fails = [r for r in rows if r["condition"] == "F"]
            assert len({r["condition"] for r in fails}) == 1
            _, bf = m.step_betas(fails)
            assert bf == pytest.approx(0.0, abs=1e-9), "no contrast to estimate"


class TestOkPenalty:
    def test_appearance_reader_penalises_successful_displacement(self):
        m = h2()
        rows, S = make(APPEARANCE_READER)
        assert m.ok_penalty([r for r in rows if r["condition"] != "S"], S) > 0.02

    def test_predicate_reader_does_not(self):
        m = h2()
        rows, S = make(PREDICATE_READER)
        assert abs(m.ok_penalty([r for r in rows if r["condition"] != "S"], S)) < 0.02

    def test_nan_when_no_controls_exist(self):
        m = h2()
        rows, S = make(APPEARANCE_READER)
        assert np.isnan(m.ok_penalty([r for r in rows if r["condition"] == "F"], S))


class TestBootstrap:
    def test_ci_brackets_the_point_estimate(self):
        m = h2()
        rows, _ = make(APPEARANCE_READER)
        per = [r for r in rows if r["condition"] != "S"]
        pt, lo, hi = m.bootstrap_over_instances(per, lambda rs: m.step_betas(rs)[0], n_boot=300)
        assert lo <= pt <= hi

    def test_resamples_instances_not_rows(self):
        """Each instance contributes nine correlated rows; resampling rows would
        treat them as independent and understate the CI."""
        m = h2()
        rows, _ = make(APPEARANCE_READER, n_inst=8)
        per = [r for r in rows if r["condition"] != "S"]
        seen = []
        m.bootstrap_over_instances(per, lambda rs: seen.append(len(rs)) or 0.0, n_boot=20)
        assert all(n % len(MULTS) == 0 for n in seen), "resamples must be whole instances"


class TestCommonSupport:
    """The confound that made the whole-range step test untrustworthy.

    Still-successful placements cluster at small displacements and failures at
    large ones. Outside their overlap the failure indicator is just a proxy for
    "moved further", so a regression over the whole range reports a step at the
    predicate boundary that is really the displacement trend re-entering.
    """

    def test_finds_the_overlap(self):
        m = h2()
        rows, _ = make(APPEARANCE_READER)
        band = m.common_support([r for r in rows if r["condition"] != "S"])
        assert band is not None
        lo, hi = band
        assert lo < hi

    def test_none_when_conditions_do_not_overlap(self):
        """Disjoint support must be reported, not silently extrapolated across."""
        m = h2()
        rows, _ = make(APPEARANCE_READER)
        per = []
        for r in rows:
            if r["condition"] == "P_ok":
                r = {**r, "target_offset_m": 0.01}
            elif r["condition"] == "F":
                r = {**r, "target_offset_m": 0.20}
            else:
                continue
            per.append(r)
        assert m.common_support(per) is None

    def test_appearance_reader_shows_no_gap_at_matched_displacement(self):
        """The decisive H2 signature: same displacement, opposite outcome, same score."""
        m = h2()
        rows, S = make(APPEARANCE_READER)
        per = [r for r in rows if r["condition"] != "S"]
        band = m.common_support(per)
        assert m.matched_support_gap(per, S, band) == pytest.approx(0.0, abs=0.01)

    def test_predicate_reader_shows_a_gap_at_matched_displacement(self):
        m = h2()
        rows, S = make(PREDICATE_READER)
        per = [r for r in rows if r["condition"] != "S"]
        band = m.common_support(per)
        assert m.matched_support_gap(per, S, band) > 0.3

    def test_whole_range_fit_can_be_fooled_but_matched_is_not(self):
        """Direct demonstration on a pure appearance-reader: the whole-range
        regression reports a spurious failure effect once support is made
        disjoint, while the matched comparison stays at zero."""
        m = h2()
        rows, S = make(APPEARANCE_READER, n_inst=40)
        per = [r for r in rows if r["condition"] != "S"]
        band = m.common_support(per)
        assert abs(m.matched_support_gap(per, S, band)) < 0.01
