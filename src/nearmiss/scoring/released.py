"""Released robotics reward models used as anchors (§4.3).

Risk table (§8): if these weights turn out to be unavailable, the paper survives
on the general-VLM class alone, since VLM-as-judge is the dominant practice
anyway. So this module is allowed to fail loudly at import time without taking
the sweep down with it — the ladder skips rungs whose backend cannot load.

TODO(§4.3): confirm TopReward weights are actually released.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import Scorer


class ReleasedRMScorer(Scorer):
    def score_episode(self, frames: np.ndarray, task: str, **kwargs) -> tuple[float, Any]:
        raise NotImplementedError(
            f"Week 2: wrap {self.variant.model!r}. Map its native output onto [0, 1] and "
            "record the raw value — RoboReward emits a 1-5 progress score, which is "
            "exactly the graded case §4.4 cares about."
        )
