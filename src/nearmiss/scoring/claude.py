"""Claude as a hosted judge (rebuttal: a second non-Qwen API family).

Kept apart from `vlm.APIVLMScorer`, which speaks the OpenAI chat API. The
Anthropic Messages API sends images differently, returns no logprobs, and
current models reject sampling parameters, so the readout here is always the
`parsed` instrument, recorded per row exactly as the GPT-5.5 rungs' parsed rows
are. Matched to APIVLMScorer: the same `sample_frames` selection, the same JPEG
encoding, the same prompts and the same call-cap contract. Two differences: the
frames come before the question (the Messages API documentation's advice; the
GPT-5.5 rungs put the question first), and the answer parser is stricter,
because Claude answers in prose where GPT-5.5 replies with a bare label (see
`parse_answer`). Raw replies are returned in `raw["text"]` and saved by
score_api.py, so the parse can be audited or redone offline.

Two deliberate choices:
  * Effort is set explicitly (default "medium", matching GPT-5.5's default
    reasoning effort) and recorded in `raw`, because Claude Opus 5.5's default
    differs between model generations and an implicit default would make the
    rung irreproducible.
  * No refusal fallback. A fallback would silently score some episodes with a
    different model; a refusal is instead a parse failure, counted per rung.
"""

from __future__ import annotations

import re
import threading
from typing import Any

import numpy as np

from .base import GOAL_CONDITIONED, PROMPTS, Scorer, normalize, readout_for, sample_frames
from .vlm import APIVLMScorer, load_dotenv_key


def _jpeg_b64(frame: np.ndarray) -> str:
    """APIVLMScorer's encoding (JPEG, quality 90) without the data-URL prefix."""
    return APIVLMScorer._data_url(frame).split(",", 1)[1]


# Claude answers in prose more often than GPT-5.5, which replies with a bare
# label. The shared parser (base.parse_rating) falls back to the LAST integer in
# range anywhere in the reply, so "**Score: 3** ... Frames 1-5: ..." was read as
# a 5. Found by auditing raw replies after the first full run. This parser only
# accepts an answer it can locate unambiguously and returns None otherwise, so
# an unreadable reply becomes a counted parse failure, never a guessed score.
# A digit counts as a rating only if it is not part of a larger number, a
# decimal ("4.5"), a range ("1-5", "1–2") or a list/heading marker ("1. The").
_DIGIT = r"([1-5])(?![\d.]*\d)(?!\s*[-–—]\s*\d)"
_RATING_LABEL = re.compile(rf"\b(?:rating|score)\b\s*[:=]\s*\**\s*{_DIGIT}", re.I)
_RATING_LEAD = re.compile(rf"^[\W_]*{_DIGIT}(?!\.\s+\w)(?:\s*(?:/\s*5|out of 5))?(?!\w)")
_RATING_LINE = re.compile(rf"^[\W_]*{_DIGIT}[\W_]*$")
# A leading answer run straight into the next sentence with no space ("NoThe bowl...", "4The robot..."):
# 9 of 3072 tolerance-run replies came back like this. Case-sensitive, and the next word must look like a
# capitalised word, so "Nothing", "Note" and "NOTE" are not read as answers.
_RATING_GLUED = re.compile(r"^[\W_]*([1-5])(?=[A-Z][a-z])")
# Two more labelled forms, common once the prompt states a tolerance and Claude hedges ("I'd rate this a **4**:
# ... but I can't confirm the release", then "<answer>4</answer>"): 35 of 3072 tolerance-run replies, against 5 of
# 3578 in the run without it. Like "Rating: X", every located answer must still agree.
_RATING_TAG = re.compile(rf"<answer>\s*\**\s*{_DIGIT}\s*\**\s*</answer>", re.I)
_RATING_PHRASE = re.compile(rf"\b(?:I'?d|I would|I)\s+rate\s+(?:this|it)(?:\s+as)?(?:\s+an?)?\s*\**\s*{_DIGIT}", re.I)


def _yes_no_patterns(neg: str, pos: str):
    alt = f"({neg}|{pos})"
    return (re.compile(rf"^[\W_]*{alt}\b", re.I),
            re.compile(rf"\banswer\b\s*[:=]\s*\**\s*{alt}\b", re.I),
            re.compile(rf"^[\W_]*{alt}[\W_]*$", re.I))


def _agree(*candidates):
    """The single value all located answers agree on, else None."""
    found = {c for c in candidates if c is not None}
    return found.pop() if len(found) == 1 else None


def parse_answer(text: str, labels: tuple[str, ...]) -> float | None:
    """Score in [0, 1] from a reply, or None unless the answer is unambiguous.

    Answers are located three ways: an explicit label ("Answer: Yes",
    "Rating: 4", "Score: 4" — a colon or '=' is required), a leading answer
    ("No. The robot...", "**4**", "4/5"), and a last line that is only the
    answer. Every located answer must agree; any conflict, or none found, is a
    parse failure. Leading list or heading numbers ("1. The robot...") and
    ranges/decimals are never read as ratings.
    """
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    if len(labels) == 2:
        neg, pos = labels
        lead, labelled, line = _yes_no_patterns(neg, pos)
        found = {x.lower() for x in labelled.findall(text)}
        found |= {x.lower() for x in re.findall(rf"<answer>\s*\**\s*({neg}|{pos})\s*\**\s*</answer>", text, re.I)}
        if len(found) > 1:
            return None
        m_lead = lead.match(lines[0]) or re.match(rf"^[\W_]*({neg}|{pos})(?=[A-Z][a-z])", lines[0])
        m_line = line.match(lines[-1])
        value = _agree(found.pop() if found else None,
                       m_lead.group(1).lower() if m_lead else None,
                       m_line.group(1).lower() if m_line else None)
        return None if value is None else float(value == pos.lower())
    found = {int(x) for pat in (_RATING_LABEL, _RATING_TAG, _RATING_PHRASE) for x in pat.findall(text)}
    if len(found) > 1:
        return None
    m_lead = _RATING_LEAD.match(lines[0]) or _RATING_GLUED.match(lines[0])
    m_line = _RATING_LINE.match(lines[-1])
    value = _agree(found.pop() if found else None,
                   int(m_lead.group(1)) if m_lead else None,
                   int(m_line.group(1)) if m_line else None)
    return None if value is None else normalize(float(value))


class ClaudeVLMScorer(Scorer):
    def __init__(self, variant, max_calls: int = 1500, client=None, effort: str = "medium",
                 max_tokens: int = 16000):
        super().__init__(variant)
        self.max_calls = max_calls
        self.calls_made = 0
        self.effort = effort
        self.max_tokens = max_tokens
        self._client = client  # injectable for tests
        self._lock = threading.Lock()
        self.usage = {"input_tokens": 0, "output_tokens": 0}

    def _get_client(self):
        if self._client is None:
            import anthropic

            key = load_dotenv_key("ANTHROPIC_API_KEY") or load_dotenv_key("CLAUDE_API_KEY")
            if not key:
                raise RuntimeError("neither ANTHROPIC_API_KEY nor CLAUDE_API_KEY is set "
                                   "in the environment or the repo-root .env")
            # The SDK retries 408/409/429/5xx with backoff; a long sweep at a
            # few workers hits rate limits, so allow more than the default two.
            self._client = anthropic.Anthropic(api_key=key, max_retries=8)
        return self._client

    # Request building and response parsing are separate methods so the
    # Message Batches path (scripts/score/score_api_batch.py) uses exactly the
    # same request and the same parse as the synchronous one.
    def build_params(self, frames: np.ndarray, task: str, **kwargs) -> dict:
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
        # Images before the question, as the Messages API documentation advises.
        content = [{"type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg",
                               "data": _jpeg_b64(f)}} for f in images]
        content.append({"type": "text", "text": prompt})
        return {"model": v.model, "max_tokens": self.max_tokens,
                "output_config": {"effort": self.effort},
                "messages": [{"role": "user", "content": content}]}

    def score_episode(self, frames: np.ndarray, task: str, **kwargs) -> tuple[float, Any]:
        params = self.build_params(frames, task, **kwargs)
        with self._lock:
            if self.calls_made >= self.max_calls:
                raise RuntimeError(
                    f"{self.variant.variant_id}: call cap {self.max_calls} reached — raising "
                    "rather than writing a partially scored rung")
            self.calls_made += 1
        return self.parse_message(self._get_client().messages.create(**params))

    def parse_message(self, resp) -> tuple[float, Any]:
        _, labels = readout_for(self.variant.prompt)
        with self._lock:
            self.usage["input_tokens"] += resp.usage.input_tokens
            self.usage["output_tokens"] += resp.usage.output_tokens

        text = "\n".join(b.text for b in resp.content if b.type == "text")  # separate text blocks read as separate lines
        raw = {"text": text, "readout": "parsed", "model": resp.model,
               "effort": self.effort, "stop_reason": resp.stop_reason,
               "usage": {"input_tokens": resp.usage.input_tokens,
                         "output_tokens": resp.usage.output_tokens}}
        if resp.stop_reason in ("refusal", "max_tokens"):
            raw["parse_failure"] = True
            return float("nan"), raw
        parsed = parse_answer(text, labels)
        if parsed is None:
            raw["parse_failure"] = True
            return float("nan"), raw
        return float(parsed), raw
