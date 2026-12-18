"""Gemini as a hosted judge (rebuttal: a third non-Qwen API family).

Run in full with Gemini 4 Argon (`gemini-4-argon`), Google's frontier model and
the counterpart of GPT-5.5 and Claude Opus 5.5, on both prompts (2026-11-11).
Gemini Robotics-ER 2, whose documentation lists robot success detection among
its uses, was piloted first on 50 rollouts (2026-11-08) and fell below the
screen there (gross AUROC .54 and .53), so it was not run in full.

Scored through the Batch API (scripts/score/score_api_batch.py). A batch input
line carries a REST `GenerateContentRequest`, so the request is built here as
that JSON, and the synchronous `score_episode` posts the very same JSON to
`generateContent`: a one-call smoke test therefore validates the batch request
exactly. The parse takes the REST `GenerateContentResponse` JSON that both paths
return.

Matched to ClaudeVLMScorer: the same `sample_frames` selection, JPEG encoding,
prompts, frames-before-question order, the strict `parse_answer`, and the rule
that an abnormal finish is a counted parse failure, never a guessed score.
Settings that differ from the model's defaults are explicit and recorded:
  * thinking_level "medium". ER 2 defaults to "high"; "medium" is the effort the
    Claude and GPT-5.5 rungs ran at, and the level Google recommends for ER 2.
  * Media resolution is left at the API default, so the model sees the frames
    the way Google intends.
Thinking tokens are billed as output tokens, so usage counts them as output.
"""

from __future__ import annotations

import re
import threading
from typing import Any

import numpy as np

from .base import GOAL_CONDITIONED, PROMPTS, Scorer, readout_for, sample_frames
from .claude import _jpeg_b64, parse_answer
from .vlm import load_dotenv_key

GENERATE_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def _get(d: Any, name: str) -> Any:
    """A field by its REST (lowerCamel) name or its proto (snake_case) name."""
    if not isinstance(d, dict):
        return None
    if name in d:
        return d[name]
    return d.get(re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower())


class GeminiVLMScorer(Scorer):
    def __init__(self, variant, max_calls: int = 1500, client=None,
                 thinking_level: str = "medium", max_output_tokens: int = 16000):
        super().__init__(variant)
        self.max_calls = max_calls
        self.calls_made = 0
        self.thinking_level = thinking_level
        self.max_output_tokens = max_output_tokens  # matches ClaudeVLMScorer's max_tokens
        self._client = client  # injectable for tests
        self._lock = threading.Lock()
        self.usage = {"input_tokens": 0, "output_tokens": 0, "thought_tokens": 0}

    @staticmethod
    def _api_key() -> str:
        key = load_dotenv_key("GEMINI_API_KEY") or load_dotenv_key("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("neither GEMINI_API_KEY nor GOOGLE_API_KEY is set "
                               "in the environment or the repo-root .env")
        return key

    def _get_client(self):
        """google-genai client, used for the Batch API's file and job calls."""
        if self._client is None:
            from google import genai

            # Preview models (ER 2 among them) are served only on v1beta, where
            # score_episode's REST call goes too; google-genai 3.x defaults to v1,
            # which answers batch creation for them with 404.
            self._client = genai.Client(api_key=self._api_key(),
                                        http_options={"api_version": "v1beta"})
        return self._client

    def build_request(self, frames: np.ndarray, task: str, **kwargs) -> dict:
        """REST GenerateContentRequest JSON: one batch line's `request`."""
        v = self.variant
        fr = sample_frames(frames, v.n_frames, shuffle=v.shuffle_frames)
        prompt = PROMPTS[v.prompt].format(n=len(fr), task=task,
                                          tolerance=kwargs.get("tolerance", ""))
        images = list(fr)
        if v.prompt in GOAL_CONDITIONED:
            goal = kwargs.get("goal_image")
            if goal is None:
                raise ValueError(f"{v.variant_id}: goal-conditioned prompt without goal_image")
            images = [goal] + images
        parts = [{"inline_data": {"mime_type": "image/jpeg", "data": _jpeg_b64(f)}}
                 for f in images]
        parts.append({"text": prompt})
        return {"contents": [{"role": "user", "parts": parts}],
                "generation_config": {
                    "max_output_tokens": self.max_output_tokens,
                    "thinking_config": {"thinking_level": self.thinking_level}}}

    def score_episode(self, frames: np.ndarray, task: str, **kwargs) -> tuple[float, Any]:
        body = self.build_request(frames, task, **kwargs)
        with self._lock:
            if self.calls_made >= self.max_calls:
                raise RuntimeError(
                    f"{self.variant.variant_id}: call cap {self.max_calls} reached — raising "
                    "rather than writing a partially scored rung")
            self.calls_made += 1
        import requests

        resp = requests.post(GENERATE_URL.format(model=self.variant.model), json=body,
                             headers={"x-goog-api-key": self._api_key()}, timeout=600)
        if resp.status_code != 200:
            raise RuntimeError(f"{self.variant.variant_id}: HTTP {resp.status_code}: "
                               f"{resp.text[:800]}")
        return self.parse_response(resp.json())

    def parse_response(self, resp: dict) -> tuple[float, Any]:
        _, labels = readout_for(self.variant.prompt)
        um = _get(resp, "usageMetadata") or {}
        n_in = int(_get(um, "promptTokenCount") or 0)
        n_think = int(_get(um, "thoughtsTokenCount") or 0)
        n_out = int(_get(um, "candidatesTokenCount") or 0) + n_think
        with self._lock:
            self.usage["input_tokens"] += n_in
            self.usage["output_tokens"] += n_out
            self.usage["thought_tokens"] += n_think

        cands = _get(resp, "candidates") or []
        cand = cands[0] if cands else {}
        parts = _get(_get(cand, "content"), "parts") or []
        # Thought summaries (only returned on request) are not the answer.
        text = "".join(p.get("text", "") for p in parts
                       if isinstance(p, dict) and not p.get("thought"))
        finish = _get(cand, "finishReason")
        if not cands:
            finish = f"NO_CANDIDATES:{_get(_get(resp, 'promptFeedback'), 'blockReason')}"
        raw = {"text": text, "readout": "parsed",
               "model": _get(resp, "modelVersion") or self.variant.model,
               "thinking_level": self.thinking_level, "finish_reason": finish,
               "usage": {"input_tokens": n_in, "output_tokens": n_out, "thought_tokens": n_think}}
        if finish != "STOP":
            raw["parse_failure"] = True
            return float("nan"), raw
        parsed = parse_answer(text, labels)
        if parsed is None:
            raw["parse_failure"] = True
            return float("nan"), raw
        return float(parsed), raw
