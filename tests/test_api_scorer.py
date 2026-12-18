"""Known-answer tests for the API anchor scorer.

The two invalid-readout incidents in this project were both a disagreement
between where the answer was and where the reader looked. An API judge adds
new ways to have that disagreement — no logprobs at all (reasoning models), an
answer wrapped in prose, silent truncation at a spend cap — so each gets a
planted test. The client is faked; nothing here touches the network or a key.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nearmiss.ladder import LadderVariant  # noqa: E402
from nearmiss.scoring.vlm import APIVLMScorer, load_dotenv_key  # noqa: E402

FRAMES = np.zeros((16, 32, 32, 3), dtype=np.uint8)


def fake_response(text: str, top: list[tuple[str, float]] | None):
    """Build a chat-completions-shaped response with optional top_logprobs."""
    import math

    logprobs = None
    if top is not None:
        toks = [SimpleNamespace(token=t, logprob=math.log(p)) for t, p in top]
        logprobs = SimpleNamespace(content=[SimpleNamespace(top_logprobs=toks)])
    return SimpleNamespace(
        model="fake-model",
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), logprobs=logprobs)],
    )


class FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        r = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        if isinstance(r, Exception):
            raise r
        return r


def scorer(responses, prompt="binary", max_calls=10):
    v = LadderVariant(variant_id="api_test", backend="api_vlm",
                      model="fake-model", prompt=prompt)
    return APIVLMScorer(v, max_calls=max_calls, client=FakeClient(responses))


class TestLogprobsReadout:
    def test_binary_probability_weighted(self):
        # P(Yes)=0.6, P(No)=0.3 -> score 0.6/0.9
        s = scorer([fake_response("Yes", [("Yes", 0.6), ("No", 0.3), (",", 0.1)])])
        score, raw = s.score_episode(FRAMES, "put the bowl on the plate")
        assert raw["readout"] == "logprobs"
        assert score == pytest.approx(0.6 / 0.9)

    def test_graded_expectation(self):
        # E[r] = 0.5*4 + 0.5*5 = 4.5 -> normalized (4.5-1)/4
        s = scorer([fake_response("4", [("4", 0.5), ("5", 0.5)])], prompt="zero_shot")
        score, raw = s.score_episode(FRAMES, "t")
        assert raw["readout"] == "logprobs"
        assert score == pytest.approx((4.5 - 1.0) / 4.0)

    def test_low_mass_episode_falls_back_and_is_labelled(self):
        # Rung resolves to logprobs on episode 1, then an episode arrives with
        # the mass elsewhere. The parsed fallback must be used AND recorded —
        # a mass-based number and a parsed number must never share a label.
        ok = fake_response("Yes", [("Yes", 0.9)])
        low = fake_response("No", [("I", 0.9)])
        s = scorer([ok, low, low])
        s.score_episode(FRAMES, "t")
        score, raw = s.score_episode(FRAMES, "t")
        assert raw["readout"] == "parsed_fallback"
        assert score == 0.0


class TestParsedReadout:
    def test_no_logprobs_resolves_to_parsed(self):
        # Reasoning-family response: text only, no logprobs at all.
        s = scorer([fake_response("Yes, the task was completed.", None)])
        score, raw = s.score_episode(FRAMES, "t")
        assert raw["readout"] == "parsed"
        assert score == 1.0

    def test_graded_parse(self):
        s = scorer([fake_response("Rating: 4", None)], prompt="zero_shot")
        score, raw = s.score_episode(FRAMES, "t")
        assert score == pytest.approx((4 - 1) / 4)

    def test_unreadable_first_episode_aborts_the_rung(self):
        # Neither mass nor a parseable answer: the rung must die on episode 1,
        # not produce 1,000 plausible NaNs.
        s = scorer([fake_response("As an AI, describing the scene...", None)])
        with pytest.raises(RuntimeError, match="readout invalid"):
            s.score_episode(FRAMES, "t")

    def test_later_parse_failure_is_nan_and_flagged(self):
        ok = fake_response("No", None)
        bad = fake_response("the gripper then rotated", None)
        s = scorer([ok, bad, bad])
        s.score_episode(FRAMES, "t")
        score, raw = s.score_episode(FRAMES, "t")
        assert np.isnan(score) and raw["parse_failure"] is True


class TestParamNegotiation:
    def test_rejected_params_are_dropped_not_retried_to_death(self):
        # A reasoning-family model rejects temperature and logprobs with
        # deterministic 400s; the scorer must adapt and succeed, record what it
        # dropped, and not burn its transient-retry budget doing so.
        rejections = [
            RuntimeError("Error code: 400 - Unsupported value: 'temperature' does "
                         "not support 0.0 with this model."),
            RuntimeError("Error code: 400 - 'logprobs' is unsupported with this model."),
        ]
        ok = fake_response("Yes, completed.", None)
        s = scorer(rejections + [ok, ok])
        score, raw = s.score_episode(FRAMES, "t")
        assert score == 1.0 and raw["readout"] == "parsed"
        assert raw["dropped_params"] == ["temperature", "top_logprobs", "logprobs"]


class TestCapAndRetry:
    def test_call_cap_raises_not_truncates(self):
        s = scorer([fake_response("Yes", [("Yes", 0.9)])], max_calls=2)
        s.score_episode(FRAMES, "t")
        s.score_episode(FRAMES, "t")
        with pytest.raises(RuntimeError, match="call cap"):
            s.score_episode(FRAMES, "t")

    def test_transient_error_is_retried(self):
        ok = fake_response("Yes", [("Yes", 0.9)])
        s = scorer([RuntimeError("rate limited"), ok, ok])
        s.max_retries = 3
        score, _ = s.score_episode(FRAMES, "t")
        assert score == pytest.approx(1.0)
        assert s.calls_made == 2  # the failed attempt counts against the cap


class TestDotenv:
    def test_env_var_wins_and_dotenv_fallback(self, tmp_path, monkeypatch):
        (tmp_path / ".env").write_text("# comment\nOPENAI_API_KEY='sk-from-file'\n")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        assert load_dotenv_key("OPENAI_API_KEY", repo_root=tmp_path) == "sk-from-file"
        monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
        assert load_dotenv_key("OPENAI_API_KEY", repo_root=tmp_path) == "sk-from-env"

    def test_missing_key_is_none(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        assert load_dotenv_key("OPENAI_API_KEY", repo_root=tmp_path) is None
