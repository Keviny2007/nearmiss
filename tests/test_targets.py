"""Known-answer tests for target resolution.

The distances these produce are the x-axis of every dose-response figure and an
input to the H2 displacement-adjusted regression, so a wrong pair would not
announce itself — it would just shift a curve. Fixtures below are copied from
real LIBERO BDDL files rather than invented, because the failure being guarded
against is precisely a plausible-looking name that belongs to the wrong object.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nearmiss.envs.targets import obj_of_interest, resolve_body, target_offset  # noqa: E402

SPATIAL = """(define (problem LIBERO_Tabletop_Manipulation)
  (:domain robosuite)
  (:language Pick up the black bowl next to the plate and place it on the plate)
  (:objects
    akita_black_bowl_1 akita_black_bowl_2 - akita_black_bowl
    cookies_1 - cookies
    glazed_rim_porcelain_ramekin_1 - glazed_rim_porcelain_ramekin
    plate_1 - plate
  )

  (:obj_of_interest
    akita_black_bowl_1
    plate_1
  )

  (:goal
    (And (On akita_black_bowl_1 plate_1))
  )
)
"""

OBJECT = """(define (problem LIBERO_Floor_Manipulation)
  (:domain robosuite)
  (:language Pick the alphabet soup and place it in the basket)
  (:objects
    alphabet_soup_1 - alphabet_soup
    basket_1 - basket
    butter_1 - butter
  )

  (:obj_of_interest
    alphabet_soup_1
    basket_1
  )

  (:goal
    (And (In alphabet_soup_1 basket_1_contain_region))
  )
)
"""


def bddl(tmp_path, text, name="t.bddl"):
    p = tmp_path / name
    p.write_text(text)
    return p


class TestObjOfInterest:
    def test_spatial_pair(self, tmp_path):
        assert obj_of_interest(bddl(tmp_path, SPATIAL)) == ("akita_black_bowl_1", "plate_1")

    def test_picks_the_target_bowl_not_the_decoy(self, tmp_path):
        """Every libero_spatial task has two black bowls. The heuristic this
        replaces took whichever MuJoCo enumerated first and was right only
        because `_1` is declared first in the XML."""
        manip, _ = obj_of_interest(bddl(tmp_path, SPATIAL))
        assert manip.endswith("_1") and "akita_black_bowl_2" != manip

    def test_object_suite_pair(self, tmp_path):
        """The case no bowl/plate heuristic can reach — the reason a second
        suite was blocked."""
        assert obj_of_interest(bddl(tmp_path, OBJECT)) == ("alphabet_soup_1", "basket_1")

    def test_missing_declaration_returns_none(self, tmp_path):
        assert obj_of_interest(bddl(tmp_path, "(define (problem X))")) is None

    def test_unexpected_arity_returns_none(self, tmp_path):
        """Better no distance than a distance between the wrong two things."""
        text = SPATIAL.replace("    akita_black_bowl_1\n    plate_1\n",
                               "    akita_black_bowl_1\n    plate_1\n    cookies_1\n")
        assert obj_of_interest(bddl(tmp_path, text)) is None


class TestResolveBody:
    POS = {
        "akita_black_bowl_1_main": [0.0, 0.0, 0.9],
        "akita_black_bowl_2_main": [0.5, 0.5, 0.9],
        "plate_1_main": [0.03, 0.04, 0.9],
    }

    def test_matches_robosuite_body_suffix(self):
        assert resolve_body(self.POS, "akita_black_bowl_1") == "akita_black_bowl_1_main"

    def test_exact_match_wins(self):
        pos = {"plate_1": [0, 0, 0], "plate_1_main": [1, 1, 1]}
        assert resolve_body(pos, "plate_1") == "plate_1"

    def test_does_not_match_a_longer_index(self):
        """`plate_1` must not resolve to `plate_11` — the separator check."""
        assert resolve_body({"plate_11_main": [0, 0, 0]}, "plate_1") is None

    def test_unknown_returns_none(self):
        assert resolve_body(self.POS, "basket_1") is None


class TestTargetOffset:
    POS = TestResolveBody.POS

    def test_measures_horizontal_distance_only(self):
        """Height is excluded deliberately: an object resting on a plate sits
        above it, and counting that as displacement would report every success
        as a few centimetres off."""
        pos = {"a_main": [0.0, 0.0, 0.90], "b_main": [0.03, 0.04, 0.99]}
        assert target_offset(pos, ("a", "b")) == pytest.approx(0.05)

    def test_uses_the_declared_bowl_not_the_decoy(self):
        """The decoy bowl is far away; picking it would report ~0.7 m for a
        placement that is actually 5 cm off."""
        assert target_offset(self.POS, ("akita_black_bowl_1", "plate_1")) == pytest.approx(0.05)
        assert target_offset(self.POS, ("akita_black_bowl_2", "plate_1")) > 0.6

    @pytest.mark.parametrize("pair", [None, ("missing_1", "plate_1"), ("plate_1", "missing_1")])
    def test_degrades_to_none_rather_than_guessing(self, pair):
        assert target_offset(self.POS, pair) is None

    def test_empty_positions_return_none(self):
        assert target_offset({}, ("akita_black_bowl_1", "plate_1")) is None
