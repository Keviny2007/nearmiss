"""Frozen-encoder embeddings: the heuristic floor and the H2 distance metric.

Two uses, one implementation (§4.3, §4.4):

  * **Heuristic floor.** Score an episode by the embedding distance between its
    final frame and a goal image. If this matches a 7B VLM on near-miss
    discrimination, that is a headline result on its own and costs almost
    nothing to run.
  * **H2 visual distance.** The regressor in `metrics.h2_regression` needs a
    measure of how visually different two trajectories are, independent of the
    reward model being tested. A frozen encoder provides it.

DINOv2 and SigLIP are reported separately throughout, because the choice of
encoder is itself a confound and averaging them would hide a disagreement.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..crop import apply_box
from .base import Scorer


class GoalDistanceScorer(Scorer):
    """score = -||emb(final_frame) - emb(goal_image)||, higher = more successful.

    The goal image must come from a *different* successful episode of the same
    task — never the same episode, which would leak the answer.
    """

    def __init__(self, variant, device: str = "cuda", batch_size: int = 32):
        super().__init__(variant)
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModel

        mid = self.variant.model
        self._processor = AutoImageProcessor.from_pretrained(mid)
        model = AutoModel.from_pretrained(mid)
        # SigLIP/CLIP-style checkpoints load as joint text-image models whose
        # forward() demands input_ids. Only the vision tower is wanted here, and
        # calling the joint model fails with "You have to specify input_ids"
        # rather than anything that names the real problem.
        self._model = getattr(model, "vision_model", model).to(self.device).eval()
        self._torch = torch

    def embed(self, images: np.ndarray) -> np.ndarray:
        """(N, H, W, 3) uint8 -> (N, D) float32, L2-normalised.

        Normalised so distances are comparable across encoders with different
        activation scales — without it, "DINOv2 distance" and "SigLIP distance"
        live on incomparable axes and the two H2 regressions cannot be read
        side by side.
        """
        self._load()
        torch = self._torch
        outs = []
        for i in range(0, len(images), self.batch_size):
            batch = [im for im in images[i : i + self.batch_size]]
            inputs = self._processor(images=batch, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self._model(**inputs)
            # SigLIP exposes a pooled vision output; DINOv2 uses the CLS token.
            if hasattr(out, "pooler_output") and out.pooler_output is not None:
                v = out.pooler_output
            else:
                v = out.last_hidden_state[:, 0]
            v = v.float()
            v = v / (v.norm(dim=-1, keepdim=True) + 1e-8)
            outs.append(v.cpu().numpy())
        return np.concatenate(outs, axis=0)

    def score_episode(
        self,
        frames: np.ndarray,
        task: str,
        goal_image: np.ndarray | None = None,
        crop_box=None,
        **kw,
    ):
        if goal_image is None:
            raise ValueError("GoalDistanceScorer needs a goal_image from a held-out success")
        # The same window is applied to both images. Cropping only one would
        # compare different regions of the scene and the distance would measure
        # the framing rather than the outcome.
        pair = apply_box(np.stack([frames[-1], goal_image]), crop_box)
        e = self.embed(pair)
        dist = float(np.linalg.norm(e[0] - e[1]))
        return -dist, {"distance": dist, "crop": list(crop_box) if crop_box else None}


def pairwise_visual_distance(encoder: GoalDistanceScorer, frames_a: np.ndarray, frames_b: np.ndarray) -> float:
    """Final-frame embedding distance, for the H2 regression (§4.4)."""
    e = encoder.embed(np.stack([frames_a[-1], frames_b[-1]]))
    return float(np.linalg.norm(e[0] - e[1]))
