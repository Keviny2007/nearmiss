"""Tests for the failure construction the H1 pilot rests on.

`release_index` decides every label in the experiment, so its edge cases matter
more than its happy path.
"""


import numpy as np

from nearmiss.data.lerobot import release_index


def actions_with_gripper(pattern: list[int]) -> np.ndarray:
    """(T, 7) actions whose last channel follows `pattern` (+1 closed, -1 open)."""
    a = np.zeros((len(pattern), 7))
    a[:, -1] = pattern
    return a


class TestReleaseIndex:
    def test_finds_the_open_transition(self):
        # closed from 3..6, opens at 7
        a = actions_with_gripper([-1, -1, -1, 1, 1, 1, 1, -1, -1])
        assert release_index(a) == 7

    def test_returns_none_when_never_released(self):
        assert release_index(actions_with_gripper([-1, -1, 1, 1, 1, 1])) is None

    def test_returns_none_when_never_grasped(self):
        assert release_index(actions_with_gripper([-1] * 8)) is None

    def test_takes_the_last_release_on_a_regrasp(self):
        """A fumbled grasp then a successful one — the final release is the one
        that matters, since it is the release that completes the task."""
        a = actions_with_gripper([-1, 1, 1, -1, -1, 1, 1, 1, -1, -1])
        assert release_index(a) == 8

    def test_matches_the_real_libero_convention(self):
        """Sanity: LIBERO episode 0 closes at 46 and opens at 101 of 110."""
        pattern = [-1] * 47 + [1] * 54 + [-1] * 9
        assert len(pattern) == 110
        assert release_index(actions_with_gripper(pattern)) == 101
