"""A fake scorer so the full pipeline runs before any model is served.

Exists for exactly one reason: §10 names the infrastructure sink as the most
likely bad outcome, and the defense is to have generation -> scoring -> metrics
-> plot working end-to-end on day one, with the real model dropped in later.
Never a ladder rung; never in a result.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..ladder import LadderVariant
from .base import Scorer

STUB_VARIANT = LadderVariant(
    variant_id="stub",
    backend="stub",
    model="none",
    notes="plumbing only — not a result",
)


class StubScorer(Scorer):
    """Emits a weak length-correlated signal with heavy noise.

    Deliberately weak: if the harness is wired wrong, a strong fake signal would
    mask it, and a pilot plot that looks convincing for the wrong reason is
    worse than no plot.
    """

    def __init__(self, variant: LadderVariant | None = None, seed: int = 0):
        super().__init__(variant or STUB_VARIANT)
        self._rng = np.random.default_rng(seed)

    def score_episode(self, frames: np.ndarray, task: str, **kwargs) -> tuple[float, Any]:
        completeness = min(len(frames) / 60.0, 1.0)
        raw = np.clip(1.0 + 4.0 * (0.5 * completeness + 0.5 * self._rng.random()), 1.0, 5.0)
        return float((raw - 1.0) / 4.0), {"stub": True, "raw": float(raw)}
