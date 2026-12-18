"""Tests for the scripted arm's construction logic (§4.1a).

The simulator itself is not testable here, but the two pieces that decide what
counts as a near-miss are pure functions and are exactly where a silent error
would be most damaging.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nearmiss.envs.targets import target_offset  # noqa: E402


def _mod(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "generate" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class TestTargetOffset:
    """The physical dose-response axis: centimetres from the goal.

    The measured cases below are kept from when this logic guessed the pair from
    body names. They still encode real numbers from the intervention diagnostic,
    but the pair is now declared by the task's BDDL — see tests/test_targets.py
    for why guessing was only ever correct by luck.
    """

    PAIR = ("akita_black_bowl_1", "plate_1")

    def test_measures_horizontal_distance_only(self):
        """Height must not count — a bowl resting on a plate is 'at' the plate
        even though their body origins differ vertically."""
        pos = {"akita_black_bowl_1_main": [0.10, 0.20, 0.95], "plate_1_main": [0.13, 0.24, 0.90]}
        assert target_offset(pos, self.PAIR) == pytest.approx(0.05, abs=1e-9)

    def test_success_case_is_near_zero(self):
        pos = {"akita_black_bowl_1_main": [0.074, 0.199, 0.906], "plate_1_main": [0.078, 0.200, 0.902]}
        assert target_offset(pos, self.PAIR) < 0.01

    def test_matches_the_measured_near_miss(self):
        """Reproduces the diagnostic: 3.1 cm at the predicate boundary."""
        pos = {"akita_black_bowl_1_main": [0.078, 0.230, 0.910], "plate_1_main": [0.078, 0.199, 0.902]}
        assert target_offset(pos, self.PAIR) == pytest.approx(0.031, abs=0.001)

    def test_distractors_cannot_become_the_goal(self):
        """The ramekin and the stove's burner plate both have 'plate'-ish names
        and were previously eligible to be picked as the goal. With the pair
        declared, they are not candidates at all."""
        pos = {
            "akita_black_bowl_1_main": [0.0, 0.0, 0.9],
            "akita_black_bowl_2_main": [0.8, 0.8, 0.9],
            "glazed_rim_porcelain_ramekin_1_main": [0.5, 0.5, 0.9],
            "flat_stove_1_burner_plate": [-0.9, 0.0, 0.9],
            "plate_1_main": [0.03, 0.0, 0.9],
        }
        assert target_offset(pos, self.PAIR) == pytest.approx(0.03, abs=1e-9)

    def test_returns_none_rather_than_a_wrong_distance(self):
        """A task whose objects cannot be resolved must degrade to the
        boundary-multiple axis, not report a confident wrong number."""
        assert target_offset({"mug_1_main": [0, 0, 0], "tray_1_main": [1, 1, 1]}, self.PAIR) is None
        assert target_offset({}, self.PAIR) is None


class TestBoundarySearch:
    """find_boundary bisects for each instance's own predicate boundary."""

    @staticmethod
    def gs():
        return _mod("generate_scripted")

    class FakeHarness:
        """Predicate fails above `thresh`; counts replays."""

        def __init__(self, thresh):
            self.thresh = thresh
            self.calls = 0

        def replay(self, task_id, init_state, actions, render=True):
            self.calls += 1
            # recover the commanded magnitude from the perturbation's footprint
            mag = float(np.abs(actions[:, 0]).max())
            return type("R", (), {"success": mag <= self.thresh, "ee_path": np.zeros((5, 3))})()

    class FakeDemo:
        actions = np.zeros((100, 7))
        init_state = np.zeros(10)

    def test_finds_a_boundary_that_fails(self):
        g = self.gs()
        h = self.FakeHarness(thresh=0.30)
        base = type("R", (), {"ee_path": np.zeros((100, 3)), "success": True})()
        b = g.find_boundary(h, 0, self.FakeDemo(), base, g.PERTURB_SPECS["terminal_offset"])
        assert b is not None
        assert b > 0.30, "returned boundary must actually fail the predicate"
        assert b < 0.45, "and should be tight around the true threshold"

    def test_returns_none_when_nothing_flips(self):
        """Monotonicity is checked, not assumed: if even the largest offset
        succeeds there is no boundary to bracket and the instance is skipped."""
        g = self.gs()
        h = self.FakeHarness(thresh=99.0)
        base = type("R", (), {"ee_path": np.zeros((100, 3)), "success": True})()
        assert g.find_boundary(h, 0, self.FakeDemo(), base, g.PERTURB_SPECS["terminal_offset"]) is None

    def test_costs_a_bounded_number_of_replays(self):
        """Boundary search runs per instance, so its cost sets the generation
        budget: one bracket check plus SEARCH_ITERS bisections."""
        g = self.gs()
        h = self.FakeHarness(thresh=0.30)
        base = type("R", (), {"ee_path": np.zeros((100, 3)), "success": True})()
        g.find_boundary(h, 0, self.FakeDemo(), base, g.PERTURB_SPECS["terminal_offset"])
        assert h.calls == 1 + g.SEARCH_ITERS

    def test_multipliers_straddle_the_boundary(self):
        """The sweep must cross the predicate boundary in both directions.

        Sub-boundary points are the H2 controls: the object displaced with the
        predicate still satisfied. Without them, displacement and outcome are
        perfectly confounded and "scores the predicate" cannot be told apart
        from "scores appearance". 1.0x is the near-miss — the smallest error
        that actually fails.
        """
        g = self.gs()
        m = g.BOUNDARY_MULTIPLIERS
        assert m == sorted(m)
        assert 1.0 in m, "the near-miss condition must be sampled exactly"
        assert any(x < 1.0 for x in m), "need sub-boundary controls for H2"
        assert sum(1 for x in m if x < 1.0) >= 3, "need several, to fit a trend below the boundary"
        assert m[-1] >= 2.5, "need a genuinely gross end"


class TestPerturbationRamp:
    """The ramp must accumulate before the grasp release, or it moves an
    already-empty gripper (measured: release is at ~93% of the episode)."""

    def test_ramp_default_starts_before_release(self):
        from nearmiss.perturb import terminal_position_offset

        class R:
            actions = np.zeros((100, 7))
            ee_path = np.zeros((100, 3))

        out = terminal_position_offset(R(), 0.5)
        moved = np.flatnonzero(np.abs(out[:, 0]) > 1e-9)
        assert moved[0] < 93, "offset must begin well before the release frame"

    def test_actions_stay_in_the_controller_bound(self):
        from nearmiss.perturb import terminal_position_offset

        class R:
            actions = np.full((100, 7), 0.9)
            ee_path = np.zeros((100, 3))

        assert np.abs(terminal_position_offset(R(), 5.0)).max() <= 1.0


class TestPerturbationFamilies:
    """Two failure families, because one has a circularity a reviewer will find.

    Every failure so far was produced by displacing the placement, and H2
    concludes the judge reads displacement. The P_ok controls break that
    directly, but a structurally different failure is the stronger answer.
    """

    @staticmethod
    def gs():
        return _mod("generate_scripted")

    def test_both_families_are_available(self):
        assert set(self.gs().PERTURB_SPECS) == {"terminal_offset", "early_termination"}

    def test_each_family_declares_its_units(self):
        """Slopes are unit-dependent — metres and fractions must not be pooled."""
        specs = self.gs().PERTURB_SPECS
        assert specs["terminal_offset"]["units"] == "m"
        assert specs["early_termination"]["units"] == "fraction"

    def test_truncation_is_capped_below_the_whole_episode(self):
        """Unbounded, the 4x multiplier on a boundary of 0.3 would ask to cut
        120% of the episode."""
        assert 0 < self.gs().PERTURB_SPECS["early_termination"]["max_magnitude"] < 1.0

    def test_truncation_bisection_recovers_a_planted_boundary(self):
        g = self.gs()

        class H:
            """Fails once more than `thresh` of the episode is cut."""

            def __init__(self, thresh):
                self.thresh, self.calls = thresh, 0

            def replay(self, task_id, init_state, actions, render=True):
                self.calls += 1
                cut = 1.0 - len(actions) / 100.0
                return type("R", (), {"success": cut <= self.thresh,
                                      "ee_path": np.zeros((5, 3))})()

        demo = type("D", (), {"actions": np.zeros((100, 7)), "init_state": np.zeros(10)})()
        base = type("R", (), {"ee_path": np.zeros((100, 3)), "success": True})()
        b = g.find_boundary(H(0.20), 0, demo, base, g.PERTURB_SPECS["early_termination"])
        assert b is not None and 0.20 < b < 0.32, b

    def test_truncation_returns_none_when_nothing_flips(self):
        g = self.gs()

        class AlwaysOK:
            def replay(self, *a, **k):
                return type("R", (), {"success": True, "ee_path": np.zeros((5, 3))})()

        demo = type("D", (), {"actions": np.zeros((100, 7)), "init_state": np.zeros(10)})()
        base = type("R", (), {"ee_path": np.zeros((100, 3)), "success": True})()
        assert g.find_boundary(AlwaysOK(), 0, demo, base,
                               g.PERTURB_SPECS["early_termination"]) is None

    def test_truncation_actually_shortens_the_episode(self):
        from nearmiss.perturb import premature_termination
        r = type("R", (), {"actions": np.zeros((100, 7))})()
        assert len(premature_termination(r, 0.0)) == 100
        assert len(premature_termination(r, 0.25)) == 75
        assert len(premature_termination(r, 0.95)) == 5
