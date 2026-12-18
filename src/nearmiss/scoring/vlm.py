"""VLM-as-judge rungs. Requires the `vlm` extra.

Readout note. The rating is taken from the logit distribution over the tokens
"1".."5" at the first generated position, not from generated text:

  score = E[r] = sum_r r * p(r)   normalized onto [0, 1]

Three reasons, all of which matter for this project specifically. It is one
forward pass instead of a generation loop, which is the difference between a
feasible and an infeasible sweep at ~120k calls (§7). It cannot produce a parse
failure, so a rung's score distribution is never contaminated by formatting
noise (§4.4). And it is continuous, so AUROC and the discrimination slope see
the model's actual graded belief rather than a rounded integer — with only five
output levels, a discretized score buries exactly the small differences the
near-miss question is about.

CoT rungs cannot use this path and fall back to generation + parsing, since
their answer does not come at the first position.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..crop import apply_box
from .compat import allow_unknown_processor_kwargs
from .base import (
    GOAL_CONDITIONED,
    PROMPTS,
    Scorer,
    normalize,
    parse_rating,
    readout_for,
    sample_frames,
)


class HFVLMScorer(Scorer):
    """Locally served open-weights VLM (Qwen2.5-VL and friends)."""

    # Below this share of probability mass on the answer tokens, the readout is
    # not measuring the model's answer.
    MASS_FLOOR = 0.20

    def __init__(self, variant, device: str = "cuda", max_pixels: int = 200704):
        super().__init__(variant)
        self.device = device
        self.max_pixels = max_pixels  # caps vision tokens per frame; 200704 = 256*28*28
        self._model = None
        self._processor = None
        self._rating_ids = None
        self._candidate_ids = {}
        self._label_form = None
        self._checked_readout = False

    def _load(self, attempts: int = 4, backoff_s: float = 20.0):
        if self._model is not None:
            return
        import time

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        mid = self.variant.model
        # Molmo2 ships a custom model class; without trust_remote_code the load
        # prompts on stdin and then fails, which in a batch job reads as an
        # unavailable model rather than a missing flag. Its processor was also
        # written against transformers 4.x -- see compat for why absorbing its
        # kwargs is faithful to the shipped model rather than a workaround.
        allow_unknown_processor_kwargs()
        self._processor = AutoProcessor.from_pretrained(
            mid, max_pixels=self.max_pixels, trust_remote_code=True)

        # Retry the load. When several variants run back-to-back in one job, a
        # process can hit "CUDA driver initialization failed" because the
        # previous process's context has not been torn down yet — transient,
        # and observed once in the H1 sweep, where it cost a whole variant. The
        # cost of a retry is seconds; the cost of not retrying is a rerun.
        last = None
        for i in range(attempts):
            try:
                self._model = AutoModelForImageTextToText.from_pretrained(
                    mid, dtype=torch.bfloat16, device_map=self.device,
                    trust_remote_code=True,
                ).eval()
                break
            except RuntimeError as e:
                if "CUDA" not in str(e):
                    raise
                last = e
                print(f"  model load attempt {i+1}/{attempts} failed ({e}); retrying", flush=True)
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                time.sleep(backoff_s)
        else:
            raise RuntimeError(f"model load failed after {attempts} attempts: {last}")

        tok = self._processor.tokenizer
        _, labels = readout_for(self.variant.prompt)

        # Which token actually follows the answer prefix — the bare label ("5",
        # "True") or the space-prefixed one (" 5", " True") — is a property of the
        # tokenizer, not something derivable from the prefix. Both forms usually
        # exist as single tokens in a BPE vocabulary, so whichever is resolved
        # gets scored, and scoring the other measures a position the model never
        # writes to. That failure is silent: it yields a full set of plausible
        # scores and a textbook dose-response curve.
        #
        # Two attempts got this wrong by reasoning about it. The first tried the
        # spaced form always. The second derived it from the prefix — every prefix
        # here ends with a space, so it switched to the bare form — and would have
        # invalidated every Qwen2.5-VL rung, which wants the spaced form anyway;
        # only the score cache hid it. Qwen3-VL, asked with a prefix ending in a
        # space, puts 0.53 on " True" and 0.15 on the bare digits.
        #
        # So both candidate sets are resolved here and the choice is made by
        # measurement on the first clip (see `_pick_label_ids`) — whichever
        # carries more probability mass is the one the model is actually using.
        self._candidate_ids = {}
        for form in ("spaced", "bare"):
            ids = []
            for lab in labels:
                text = f" {lab}" if form == "spaced" else lab
                enc = tok.encode(text, add_special_tokens=False)
                if len(enc) != 1:
                    ids = None
                    break
                ids.append(enc[0])
            if ids and len(set(ids)) == len(ids):
                self._candidate_ids[form] = ids
        if not self._candidate_ids:
            raise RuntimeError(
                f"no single-token form of {list(labels)} exists for {mid} — the logit "
                "readout needs one token per label")
        self._rating_ids = self._candidate_ids.get(
            "spaced", self._candidate_ids.get("bare"))

    def _pick_label_ids(self, full_probs) -> str:
        """Choose the label token form the model is actually using.

        Called once, on the first scored clip. Picks by probability mass rather
        than by a rule about prefixes and spaces, because that rule is a property
        of each tokenizer and has now been guessed wrong twice.
        """
        best = max(self._candidate_ids,
                   key=lambda f: float(full_probs[self._candidate_ids[f]].sum()))
        self._rating_ids = self._candidate_ids[best]
        self._label_form = best
        if len(self._candidate_ids) > 1:
            masses = {f: round(float(full_probs[i].sum()), 4)
                      for f, i in self._candidate_ids.items()}
            print(f"  [{self.variant.variant_id}] label form: {best} (mass {masses})",
                  flush=True)
        return best

    def _to_pil(self, frames: np.ndarray):
        from PIL import Image

        return [Image.fromarray(f) for f in frames]

    def _build_inputs(self, frames: np.ndarray, prompt: str, suffix: str = ""):
        images = self._to_pil(frames)
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        text = self._processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(text=[text + suffix], images=images, return_tensors="pt")
        return {k: v.to(self._model.device) for k, v in inputs.items()}

    def score_episode(
        self,
        frames: np.ndarray,
        task: str,
        goal_image: np.ndarray | None = None,
        crop_box=None,
        **kwargs,
    ) -> tuple[float, Any]:
        self._load()
        import torch

        v = self.variant
        sel = sample_frames(frames, v.n_frames, shuffle=v.shuffle_frames)
        # Crop before downsampling: the two are separate ladder axes and doing
        # it the other way round would make a tight crop of a low-res frame a
        # handful of pixels, silently entangling them.
        sel = apply_box(sel, crop_box)
        if v.resolution is not None:
            sel = self._downsample(sel, v.resolution)
        prompt = PROMPTS[v.prompt].format(n=len(sel), task=task, examples="",
                                          tolerance=kwargs.get("tolerance", ""))

        if v.prompt == "cot":
            return self._score_by_generation(sel, prompt)

        images = sel
        if v.prompt in GOAL_CONDITIONED:
            if goal_image is None:
                raise ValueError(f"{v.variant_id}: prompt {v.prompt!r} needs a goal_image")
            # The reference goes through exactly the same pipeline as the
            # episode frames — same window, same resolution. A rung that
            # degrades the episode but not the reference is not the degradation
            # it claims to be.
            ref = apply_box(goal_image[None], crop_box)
            if v.resolution is not None:
                ref = self._downsample(ref, v.resolution)
            images = np.concatenate([ref, sel])

        suffix, labels = readout_for(v.prompt)
        inputs = self._build_inputs(images, prompt, suffix=suffix)
        with torch.no_grad():
            logits = self._model(**inputs).logits[0, -1]

        full = torch.softmax(logits.float(), dim=-1)

        # Resolve which label token form the model uses, once, by measurement.
        if not self._checked_readout:
            self._pick_label_ids(full)

        rating_logits = logits[self._rating_ids].float()
        probs = torch.softmax(rating_logits, dim=-1).cpu().numpy()

        # Mass on the answer tokens relative to the full vocabulary. Low values
        # mean the model was not answering the question at this position, which
        # is a different failure from answering it badly — and one that makes
        # every downstream number meaningless, so it is always recorded.
        coverage = float(full[self._rating_ids].sum())

        # Fail on the first clip, not after 400. An invalid readout produces a
        # complete, plausible-looking set of scores and a textbook dose-response
        # curve; it has already done so twice here. Nothing downstream can tell
        # the difference, so the check belongs at the point of measurement.
        if not self._checked_readout:
            self._checked_readout = True
            if coverage < self.MASS_FLOOR:
                top = torch.topk(full, 5)
                toks = [
                    (self._processor.tokenizer.decode([int(t)]), round(float(p), 3))
                    for p, t in zip(top.values, top.indices)
                ]
                raise RuntimeError(
                    f"invalid readout for {v.variant_id}: only {coverage:.2%} of probability "
                    f"mass on the answer tokens (floor {self.MASS_FLOOR:.0%}).\n"
                    f"  answer prefix: {suffix!r}\n"
                    f"  model actually predicts: {toks}\n"
                    "The scored position is not where the answer goes. Fix the prefix "
                    "(scripts/score/diagnose_readout.py) rather than trusting these scores."
                )

        if len(labels) == 2:
            # P(affirmative | the two answer tokens). Covers Yes/No and
            # TOPReward's True/False identically.
            score = float(probs[1])
            expected = score
        else:
            expected = float(np.dot(probs, np.arange(1, len(labels) + 1)))
            score = normalize(expected, 1.0, float(len(labels)))

        return score, {
            "expected": expected,
            "probs": probs.round(4).tolist(),
            "argmax": int(np.argmax(probs)) + 1,
            "rating_token_mass": round(coverage, 4),
            "label_form": self._label_form,
        }

    def _score_by_generation(self, frames: np.ndarray, prompt: str) -> tuple[float, Any]:
        import torch

        inputs = self._build_inputs(frames, prompt)
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=self.variant.temperature > 0,
                temperature=self.variant.temperature or None,
            )
        text = self._processor.tokenizer.decode(
            out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        r = parse_rating(text)
        if r is None:
            return float("nan"), {"parse_failed": True, "text": text[-200:]}
        return normalize(r), {"rating": r, "text": text[-200:]}

    @staticmethod
    def _downsample(frames: np.ndarray, size: int) -> np.ndarray:
        from PIL import Image

        return np.stack(
            [
                np.asarray(
                    Image.fromarray(f).resize((size, size), Image.BILINEAR).resize(
                        (f.shape[1], f.shape[0]), Image.BILINEAR
                    )
                )
                for f in frames
            ]
        )


def load_dotenv_key(name: str, repo_root=None) -> str | None:
    """Environment first, then the repo-root .env, never anywhere else.

    Three lines of parsing rather than a python-dotenv dependency; the value is
    returned, not exported, so a child process cannot inherit it by accident.
    """
    import os
    from pathlib import Path

    if os.environ.get(name):
        return os.environ[name]
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[3]
    env = root / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line.startswith(f"{name}=") and not line.startswith("#"):
                return line.split("=", 1)[1].strip().strip("'\"")
    return None


class APIVLMScorer(Scorer):
    """Hosted anchor (OpenAI-compatible chat API), cost-capped in code.

    Readout is resolved empirically per rung, mirroring the local scorers'
    discipline rather than assuming the API behaves like a local model:

      * `logprobs` — the API is asked for top_logprobs at the first generated
        position. If the answer-label mass there clears MASS_FLOOR, the score
        is the same probability-weighted readout the HF rungs use.
      * `parsed`  — reasoning-family models return no logprobs (or bury the
        answer mid-text); the score is parsed from the generated text instead.

    Whichever the first episode validates is used for the whole rung and
    recorded in `raw["readout"]`, because a probability-mass score and a parsed
    integer are different measurement classes and must not be pooled silently
    (§4.4). If neither works on the first episode the rung aborts — the same
    fail-loudly-once contract as `HFVLMScorer._check_readout`.

    The call cap exists because at ~120k calls per suite an unbounded API rung
    would dominate the project budget. It is enforced before every call, and
    hitting it raises rather than truncating silently: a rung that scored only
    half its pool must not be written to disk as if it were complete.
    """

    MASS_FLOOR = 0.20  # kept in sync with HFVLMScorer

    def __init__(self, variant, max_calls: int = 1500, client=None,
                 detail: str = "low", max_retries: int = 5):
        super().__init__(variant)
        self.max_calls = max_calls
        self.calls_made = 0
        self.detail = detail
        self.max_retries = max_retries
        self._client = client  # injectable for the known-answer tests
        self._readout_mode = None  # resolved on the first episode

    # --- plumbing -----------------------------------------------------------

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            key = load_dotenv_key("OPENAI_API_KEY")
            if not key:
                raise RuntimeError("OPENAI_API_KEY not set and no .env at repo root")
            self._client = OpenAI(api_key=key)
        return self._client

    @staticmethod
    def _data_url(frame: np.ndarray) -> str:
        import base64
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    # Request parameters start at the local rungs' ideal (greedy, logprobs, a
    # small budget) and are negotiated down against what the served model
    # accepts. The reasoning families reject temperature pinning and logprobs
    # outright, and spend hidden reasoning tokens from the completion budget —
    # 16 tokens yields an empty answer with finish_reason=length. What was
    # dropped is recorded, because "this anchor could not be read by mass" is a
    # finding about the anchor, not a silent default.
    _NEGOTIABLE = ("temperature", "logprobs", "top_logprobs", "max_completion_tokens")

    def _request(self, content: list) -> Any:
        """One capped, retried, param-negotiated API call."""
        import time as _time

        if self.calls_made >= self.max_calls:
            raise RuntimeError(
                f"{self.variant.variant_id}: call cap {self.max_calls} reached — "
                "raising rather than writing a partially scored rung")
        client = self._get_client()
        if not hasattr(self, "_params"):
            self._params = {"temperature": 0.0, "max_completion_tokens": 1024,
                            "logprobs": True, "top_logprobs": 20}
            self.dropped_params: list[str] = []
        last = None
        attempt = 0
        while attempt < self.max_retries:
            try:
                self.calls_made += 1
                return client.chat.completions.create(
                    model=self.variant.model,
                    messages=[{"role": "user", "content": content}],
                    **self._params,
                )
            except Exception as e:
                msg = str(e)
                offending = next(
                    (p for p in self._NEGOTIABLE
                     if p in self._params and f"'{p}'" in msg
                     and ("unsupported" in msg.lower() or "not support" in msg.lower())),
                    None)
                if offending is not None:
                    # A parameter rejection is deterministic and costs no
                    # tokens: adapt once, and charge it against neither the
                    # transient-retry budget nor the call cap.
                    self.calls_made -= 1
                    self._params.pop(offending)
                    if offending == "logprobs":
                        self._params.pop("top_logprobs", None)
                        self.dropped_params.append("top_logprobs")
                    self.dropped_params.append(offending)
                    print(f"  [{self.variant.variant_id}] model rejects "
                          f"{offending!r}; continuing without it", flush=True)
                    continue
                last = e
                attempt += 1
                if attempt >= self.max_retries:
                    break
                _time.sleep(min(60.0, 2.0 ** attempt))
        raise RuntimeError(f"API call failed after {self.max_retries} attempts: {last}")

    # --- readout ------------------------------------------------------------

    def _label_mass(self, choice, labels: tuple[str, ...]) -> tuple[dict, float]:
        """Probability per label at the first generated position, or ({}, 0)."""
        lp = getattr(choice, "logprobs", None)
        if not lp or not getattr(lp, "content", None):
            return {}, 0.0
        import math

        top = lp.content[0].top_logprobs or []
        probs: dict[str, float] = {}
        for t in top:
            tok = t.token.strip()
            if tok in labels:
                probs[tok] = probs.get(tok, 0.0) + math.exp(t.logprob)
        return probs, sum(probs.values())

    @staticmethod
    def _parse_answer(text: str, labels: tuple[str, ...]) -> float | None:
        """Fallback: read the answer from generated text, scored on [0, 1]."""
        if labels == ("No", "Yes") or labels == ("False", "True"):
            t = text.strip().lower()
            for i, lab in enumerate(labels):
                if t.startswith(lab.lower()):
                    return float(i)
            return None
        r = parse_rating(text)
        return None if r is None else normalize(r)

    def _content(self, frames: np.ndarray, task: str, **kwargs) -> list:
        """The user message's content: prompt, then the goal image if any, then the frames."""
        v = self.variant
        fr = sample_frames(frames, v.n_frames, shuffle=v.shuffle_frames)
        prompt = PROMPTS[v.prompt].format(n=len(fr), task=task,
                                          tolerance=kwargs.get("tolerance", ""))
        content = [{"type": "text", "text": prompt}]
        if v.prompt in GOAL_CONDITIONED:
            goal = kwargs.get("goal_image")
            if goal is None:
                raise ValueError(f"{v.variant_id}: goal-conditioned prompt without goal_image")
            content.append({"type": "image_url",
                            "image_url": {"url": self._data_url(goal), "detail": self.detail}})
        content += [{"type": "image_url",
                     "image_url": {"url": self._data_url(f), "detail": self.detail}}
                    for f in fr]
        return content

    # --- batch (OpenAI Batch API, scripts/score/score_api_batch.py) ----------
    # A batch request can't negotiate, so it carries the parameters the
    # synchronous path settles on for a reasoning model: GPT-5.5 rejects
    # temperature and logprobs (dropped in every synchronous run), which leaves
    # the completion budget. The readout is therefore "parsed", as it resolved
    # synchronously, and the reply text is kept so parsing can be audited.
    BATCH_PARAMS = {"max_completion_tokens": 1024}

    def build_body(self, frames: np.ndarray, task: str, **kwargs) -> dict:
        """One batch line's `body` for /v1/chat/completions."""
        return {"model": self.variant.model,
                "messages": [{"role": "user", "content": self._content(frames, task, **kwargs)}],
                **self.BATCH_PARAMS}

    def parse_body(self, body: dict) -> tuple[float, Any]:
        """(score, raw) from a batch line's response body, as the synchronous parsed readout."""
        import threading

        _, labels = readout_for(self.variant.prompt)
        u = body.get("usage") or {}
        if not hasattr(self, "_usage_lock"):
            self._usage_lock = threading.Lock()
        with self._usage_lock:
            self.usage = getattr(self, "usage", {"input_tokens": 0, "output_tokens": 0})
            self.usage["input_tokens"] += u.get("prompt_tokens", 0) or 0
            self.usage["output_tokens"] += u.get("completion_tokens", 0) or 0
        choice = (body.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        raw = {"text": text, "readout": "parsed", "model": body.get("model", self.variant.model),
               "finish_reason": choice.get("finish_reason"),
               "usage": {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens")}}
        parsed = self._parse_answer(text, labels)
        if parsed is None:
            raw["parse_failure"] = True
            return float("nan"), raw
        return float(parsed), raw

    def score_episode(self, frames: np.ndarray, task: str, **kwargs) -> tuple[float, Any]:
        v = self.variant
        _, labels = readout_for(v.prompt)
        content = self._content(frames, task, **kwargs)

        resp = self._request(content)
        u = getattr(resp, "usage", None)
        if u is not None:
            # Summed across worker threads for the run's cost report.
            import threading

            if not hasattr(self, "_usage_lock"):
                self._usage_lock = threading.Lock()
            with self._usage_lock:
                self.usage = getattr(self, "usage", {"input_tokens": 0, "output_tokens": 0})
                self.usage["input_tokens"] += getattr(u, "prompt_tokens", 0) or 0
                self.usage["output_tokens"] += getattr(u, "completion_tokens", 0) or 0
        choice = resp.choices[0]
        text = choice.message.content or ""
        probs, mass = self._label_mass(choice, labels)

        if self._readout_mode is None:
            # First episode resolves the instrument for the whole rung.
            if mass >= self.MASS_FLOOR:
                self._readout_mode = "logprobs"
            elif self._parse_answer(text, labels) is not None:
                self._readout_mode = "parsed"
            else:
                raise RuntimeError(
                    f"{v.variant_id}: readout invalid on first episode — answer-label "
                    f"mass {mass:.4f} < {self.MASS_FLOOR} and text unparseable: {text!r}")
            print(f"  [{v.variant_id}] readout resolved: {self._readout_mode} "
                  f"(first-episode mass {mass:.3f})", flush=True)

        raw = {"text": text, "mass": mass, "model": getattr(resp, "model", v.model),
               "dropped_params": list(getattr(self, "dropped_params", []))}
        if self._readout_mode == "logprobs" and mass >= self.MASS_FLOOR:
            raw["readout"] = "logprobs"
            if len(labels) == 2:
                score = probs.get(labels[1], 0.0) / mass
            else:
                score = normalize(
                    sum(int(l) * p for l, p in probs.items()) / mass)
            return float(score), raw
        # Either the rung is parse-mode, or a logprobs rung hit a low-mass
        # episode; both are recorded as what actually happened to THIS episode.
        raw["readout"] = "parsed" if self._readout_mode == "parsed" else "parsed_fallback"
        parsed = self._parse_answer(text, labels)
        if parsed is None:
            # Reported per rung, never invented: the caller counts these.
            raw["parse_failure"] = True
            return float("nan"), raw
        return float(parsed), raw
