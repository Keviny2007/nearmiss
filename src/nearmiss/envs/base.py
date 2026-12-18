"""Environment harness interface (§4.2).

Two suites, LIBERO and SimplerEnv, and no third — two is the minimum for a
generality claim and the third is where week 4 disappears.

Hard time-box (§10, failure mode 1): if this is not producing scored
trajectories end-to-end by day 7, cut SimplerEnv immediately rather than at
week 4. The infrastructure sink is the single most likely bad outcome and it is
a time-allocation failure, not a scientific one.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


def force_egl() -> None:
    """MUJOCO_GL=egl for GPU offscreen rendering (§7).

    The binding constraint is CPU, not GPU: MuJoCo rendering on 12 cores will
    bottleneck trajectory generation before physics does. Call this before any
    MuJoCo import, and profile before scaling the rollout count.
    """
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


@dataclass
class RolloutResult:
    frames: np.ndarray  # (T, H, W, 3) uint8
    actions: np.ndarray  # (T, action_dim)
    ee_path: np.ndarray  # (T, 3)
    success: bool  # the simulator's verdict, not an inference
    n_steps: int
    # Final object poses, keyed by MuJoCo body name. This is what makes the
    # dose-response axis physically meaningful: "how many centimetres from the
    # plate" rather than "what perturbation magnitude did we command". It also
    # lets a run prove the intervention did what it claims — that the object
    # moved — instead of inferring it from pixels (§10 failure mode 3).
    object_pos: dict = field(default_factory=dict)
    # `success` above is True if the predicate held at any step (see
    # LiberoHarness.replay). These say whether the rollout ended that way. They are
    # None for harnesses that don't report them.
    success_final: bool | None = None  # the predicate on the final state
    success_settled: bool | None = None  # the predicate after a short idle tail, if one was asked for
    success_steps: list = field(default_factory=list)  # steps at which the predicate held


class EnvHarness(ABC):
    """Replay, perturb, re-simulate, verify."""

    name: str

    @abstractmethod
    def tasks(self) -> list[str]: ...

    @abstractmethod
    def load_demos(self, task: str, n: int) -> list[RolloutResult]:
        """Successful demonstrations — the S condition and the parents of N/G."""

    @abstractmethod
    def replay(self, task: str, instance: int, actions: np.ndarray) -> RolloutResult:
        """Execute an action sequence from a fixed initial state and render.

        Determinism matters: replaying the unperturbed actions must reproduce
        the demo's success. Assert this per task in week 1 — a harness that
        does not replay deterministically makes every downstream number
        meaningless, and it is a cheap check to skip and an expensive one to
        discover late.
        """

    @abstractmethod
    def verify(self, result: RolloutResult) -> bool:
        """Evaluate the task's success predicate on the final simulator state."""
