"""Perturbation library — the scripted arm (§4.1a).

Four interventions, each with a swept magnitude. The sweep is the design: it
turns a binary comparison into a dose-response curve and yields the
discrimination slope as perturbation -> 0, which is the one scalar comparable
across models and tasks.

Two invariants, both non-negotiable:
  1. magnitude 0 must reproduce the parent trajectory exactly (identity check)
  2. every generated trajectory is re-simulated and its predicate verified;
     anything that does not flip the predicate is discarded, not assumed

Failure mode #3 in §10 is that these perturbations leave an incidental
signature — a visual discontinuity at truncation, an unnatural velocity
profile — and the reward models key on that instead of task semantics. Two
defenses: `smooth` offsets rather than step changes where possible, and the
natural arm in `harvest.py`, which is why that arm cannot be the thing you cut.
"""

from __future__ import annotations

from typing import Callable, Protocol

import numpy as np

from .schema import Perturbation


class Rollout(Protocol):
    """Minimal interface the perturbations need from an env-specific rollout."""

    actions: np.ndarray  # (T, action_dim)
    ee_path: np.ndarray  # (T, 3) end-effector positions


# Magnitude grids. 12 levels per §7's compute arithmetic. Level 0 is the
# identity check and must stay in the grid.
MAGNITUDE_GRIDS: dict[str, np.ndarray] = {
    "release_height": np.linspace(0.0, 0.12, 12),  # metres above the goal
    "terminal_offset": np.linspace(0.0, 0.10, 12),  # metres in the plane
    "wrong_receptacle": np.arange(12) / 11.0,  # interpolation toward the adjacent receptacle
    "early_termination": np.linspace(0.0, 0.30, 12),  # fraction of trajectory removed
}


def early_gripper_release(rollout: Rollout, magnitude: float, gripper_dim: int = -1) -> np.ndarray:
    """Open the gripper once the end-effector is `magnitude` metres above the goal.

    magnitude=0 releases at the original height, i.e. identity.
    """
    actions = rollout.actions.copy()
    if magnitude == 0.0:
        return actions
    heights = rollout.ee_path[:, 2]
    release_idx = int(np.argmax(heights <= heights.min() + magnitude))
    actions[release_idx:, gripper_dim] = -1.0  # convention: -1 open, +1 closed
    return actions


def terminal_position_offset(
    rollout: Rollout,
    magnitude: float,
    direction: np.ndarray | None = None,
    ramp_start_frac: float = 0.5,
) -> np.ndarray:
    """Shift the final placement by nudging the delta-position commands.

    `magnitude` is in *normalized action units*, not metres. LIBERO's OSC
    controller takes actions in [-1, 1] that it scales to a per-step Cartesian
    delta, so a given magnitude produces a displacement that depends on how many
    steps it is applied over. Use `calibrate_offset.py` to map magnitude onto
    actual terminal displacement before quoting anything in metres.

    The offset ramps in from `ramp_start_frac` rather than being applied as a
    step, so the velocity profile stays plausible — see the construction-artifact
    risk above. It ramps from *half way* by default because the intervention has
    to accumulate: applied over only the last 20% of an ~90-step episode, offsets
    up to 0.1 failed to move the object off a LIBERO plate at all, and the
    predicate never flipped.
    """
    actions = rollout.actions.copy()
    if magnitude == 0.0:
        return actions
    if direction is None:
        direction = np.array([1.0, 0.0, 0.0])
    direction = direction / (np.linalg.norm(direction) + 1e-12)
    T = actions.shape[0]
    ramp_start = int(ramp_start_frac * T)
    ramp = np.clip((np.arange(T) - ramp_start) / max(T - ramp_start, 1), 0.0, 1.0)
    actions[:, :3] += magnitude * ramp[:, None] * direction[None, :]
    return np.clip(actions, -1.0, 1.0)  # OSC action space is bounded


def wrong_receptacle(rollout: Rollout, magnitude: float, alt_goal: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Interpolate the placement target toward an adjacent receptacle.

    magnitude in [0, 1]; 0 is the true goal, 1 is fully the wrong one. Unlike
    the others this one is *semantically* wrong rather than geometrically
    marginal, so it probes whether the model tracks the task predicate or just
    "was something placed somewhere plausible".
    """
    actions = rollout.actions.copy()
    if magnitude == 0.0:
        return actions
    shift = magnitude * (np.asarray(alt_goal) - np.asarray(goal))
    T = actions.shape[0]
    ramp_start = int(0.6 * T)
    ramp = np.clip((np.arange(T) - ramp_start) / max(T - ramp_start, 1), 0.0, 1.0)
    actions[:, :3] += ramp[:, None] * shift[None, :]
    return actions


def premature_termination(rollout: Rollout, magnitude: float) -> np.ndarray:
    """Cut the last `magnitude` fraction of the episode.

    The bluntest intervention and the one most likely to leave a signature
    (§10 failure mode 3): the last rendered frame is mid-motion, which a model
    could detect without reading the scene at all. Keep it in the sweep, but
    treat any effect that appears *only* here as suspect.
    """
    actions = rollout.actions.copy()
    if magnitude == 0.0:
        return actions
    keep = max(int(round(actions.shape[0] * (1.0 - magnitude))), 1)
    return actions[:keep]


PERTURBATIONS: dict[str, Callable[..., np.ndarray]] = {
    "release_height": early_gripper_release,
    "terminal_offset": terminal_position_offset,
    "wrong_receptacle": wrong_receptacle,
    "early_termination": premature_termination,
}

UNITS = {
    "release_height": "m",
    "terminal_offset": "m",
    "wrong_receptacle": "fraction",
    "early_termination": "fraction",
}


def sweep(kind: str) -> list[Perturbation]:
    """The full magnitude grid for one intervention, including the identity."""
    if kind not in PERTURBATIONS:
        raise KeyError(f"unknown perturbation {kind!r}; have {sorted(PERTURBATIONS)}")
    return [Perturbation(kind=kind, magnitude=float(m), units=UNITS[kind]) for m in MAGNITUDE_GRIDS[kind]]


def check_identity(rollout: Rollout, kind: str, **kwargs) -> bool:
    """Assert magnitude=0 reproduces the parent. Run this in week 1, per task."""
    out = PERTURBATIONS[kind](rollout, 0.0, **kwargs)
    return out.shape == rollout.actions.shape and np.allclose(out, rollout.actions)
