"""Data schemas shared across generation, scoring, and analysis.

One rule holds the project together: every trajectory on disk carries the
perturbation that produced it and the simulator's verdict on the success
predicate. Nothing downstream ever infers "this is really a failure" — §4.1.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Condition = Literal["S", "N", "G"]
"""S = success, N = near-miss failure, G = gross failure (§4.1)."""


@dataclass
class Perturbation:
    """A parametric intervention applied to a successful trajectory (§4.1a).

    `magnitude` is the swept quantity — the whole dose-response design lives on
    it, so it must be a scalar on a scale where 0 means "unperturbed".
    """

    kind: str  # see nearmiss.perturb.PERTURBATIONS
    magnitude: float
    units: str  # "m", "fraction", "index" — kept explicit; slopes are unit-dependent
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def is_identity(self) -> bool:
        return self.magnitude == 0.0


@dataclass
class Trajectory:
    """One episode, generated or harvested, with a verified outcome."""

    traj_id: str
    env: str  # "libero_spatial", "simpler_bridge", ...
    task: str
    instance: int  # which initial state / object layout
    condition: Condition
    success: bool  # simulator-verified predicate satisfaction, never assumed
    source: Literal["demo", "scripted", "natural"]

    frames_path: str  # relative to the data root
    n_steps: int

    perturbation: Perturbation | None = None
    parent_id: str | None = None  # the S trajectory this was derived from

    # Populated for the natural arm and for stratification (§4.1b).
    divergence: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.condition == "S" and not self.success:
            raise ValueError(f"{self.traj_id}: condition S but predicate not satisfied")
        if self.condition in ("N", "G") and self.success:
            raise ValueError(f"{self.traj_id}: condition {self.condition} but predicate satisfied")


@dataclass
class Triplet:
    """A matched S/N/G triple sharing task and initial state (§4.1)."""

    task: str
    instance: int
    success: str  # traj_id
    near_miss: str
    gross: str


@dataclass
class ScoreRecord:
    """One reward-model judgement of one trajectory.

    `raw` keeps the model's own output (a 1-5 progress integer, a token
    logprob, a distance) so the binary-vs-graded reformulation in §4.4 can be
    run after the fact without re-scoring.
    """

    traj_id: str
    variant_id: str  # a rung of the capability ladder
    score: float  # normalized to [0, 1], higher = more successful-looking
    raw: Any = None
    scale: Literal["binary", "graded", "continuous"] = "continuous"
    latency_s: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def write_jsonl(path: str | Path, records: list[Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(asdict(r) if hasattr(r, "__dataclass_fields__") else r) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]
