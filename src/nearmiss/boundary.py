"""Per-instance predicate boundaries for the scripted failure families.

A fixed magnitude grid starves the near-miss band, because the success predicate's
tolerance varies per instance. Each instance's own boundary is found by bisection
and the failure bands are defined as multiples of it.
"""

from __future__ import annotations

from .perturb import premature_termination, terminal_position_offset

RAMP_START = 0.5

# Multipliers on each instance's own predicate boundary. 1.0 is the smallest
# offset that fails; the low end is the near-miss band and the high end is a
# placement nowhere near the plate.
#
# The sub-boundary entries are the H2 test. They displace the object by a
# comparable amount while leaving the predicate *satisfied* — the bowl is moved
# but still on the plate. Sweeping continuously through the boundary separates
# two hypotheses that the failure-only sweep cannot: a model that reads the task
# predicate must show a step at 1.0, whereas a model that reads scene appearance
# will decline smoothly across it, indifferent to where success actually ends.
BOUNDARY_MULTIPLIERS = [0.25, 0.5, 0.75, 1.0, 1.15, 1.35, 1.7, 2.5, 4.0]

SEARCH_ITERS = 6


def _offset(rollout, magnitude):
    return terminal_position_offset(rollout, magnitude, ramp_start_frac=RAMP_START)


# One entry per failure family. `lo`/`hi` bracket the bisection; `hi` must
# actually fail or the instance is discarded rather than bracketed.
#
# Two families rather than one because the single-family design has a
# circularity a reviewer will find: every failure was produced by displacing the
# placement, and H2 concludes the judge reads displacement. The P_ok controls
# break that (displaced but still successful, and penalised anyway), but a
# structurally different failure is the direct answer.
#
# `early_termination` is that failure, and it is only fair on long-horizon
# suites. On a single-stage pick-and-place, truncation always ends mid-motion
# with the arm still holding the object — a signature detectable without reading
# the scene at all (§10 failure mode 3). On libero_10, whose goals are
# conjunctions like (In mug microwave) AND (Close microwave), there is a natural
# resting point between the conjuncts: the mug is placed, the door is open, the
# arm has withdrawn. That is a genuine structural near-miss — exactly the
# partial completion a 1-5 progress score is designed to represent — rather than
# a frozen frame.
PERTURB_SPECS = {
    "terminal_offset": {"apply": _offset, "lo": 0.05, "hi": 1.2,
                        "units": "m", "max_magnitude": None},
    "early_termination": {"apply": premature_termination, "lo": 0.005, "hi": 0.5,
                          "units": "fraction", "max_magnitude": 0.95},
}


def find_boundary(h, task_id, demo, base, spec, iters=SEARCH_ITERS):
    """Smallest offset magnitude that flips this instance's success predicate.

    A fixed magnitude grid starves the near-miss band, because LIBERO's
    bowl-on-plate predicate tolerates roughly five centimetres and the exact
    tolerance varies per instance with where the bowl starts relative to the
    plate. On a first pass with a shared grid, only 2 of 44 generated failures
    landed below 5 cm — the band the experiment exists to measure.

    So find each instance's own boundary and sample relative to it. Note what
    this implies for the proposal's framing: a placement three centimetres off
    is frequently *not* a failure here, so "near-miss" has to be defined by the
    predicate's tolerance rather than by an absolute distance.

    Bisection assumes the predicate is monotone in offset. That is checked, not
    assumed: `hi` must actually fail before the search runs.
    """
    lo, hi, apply = spec["lo"], spec["hi"], spec["apply"]
    pert = apply(ActionRollout(demo.actions, base.ee_path), hi)
    if h.replay(task_id, demo.init_state, pert, render=False).success:
        return None  # even the largest magnitude succeeds — nothing to bracket

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        pert = apply(ActionRollout(demo.actions, base.ee_path), mid)
        if h.replay(task_id, demo.init_state, pert, render=False).success:
            lo = mid
        else:
            hi = mid
    return hi  # smallest magnitude known to fail


class FinalStateLabels:
    """A harness whose rollouts are labelled by the predicate on the final state.

    `LiberoHarness.replay` sets `success` if the predicate held at any step. Wrap the
    harness in this to search or generate by where a rollout ended instead.
    """

    def __init__(self, harness):
        self.harness = harness

    def replay(self, *args, **kwargs):
        r = self.harness.replay(*args, **kwargs)
        r.success = r.success_final
        return r

    def __getattr__(self, name):
        return getattr(self.harness, name)


class SettledLabels(FinalStateLabels):
    """A harness whose rollouts are labelled by the predicate after an idle tail.

    Demonstrations stop about 12 steps after the task first succeeds, so a pushed
    rollout can run out of actions while the object is still falling. The idle tail
    lets whatever is moving come to rest; it isn't rendered.
    """

    def __init__(self, harness, settle_steps):
        super().__init__(harness)
        self.settle_steps = settle_steps

    def replay(self, *args, **kwargs):
        r = self.harness.replay(*args, **{**kwargs, "settle_steps": self.settle_steps})
        r.success = r.success_settled
        return r


class ActionRollout:
    """The (actions, ee_path) pair a perturbation operates on."""

    def __init__(self, actions, ee_path):
        self.actions = actions
        self.ee_path = ee_path
