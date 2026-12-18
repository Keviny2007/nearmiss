"""Known-answer tests for the Claude judge, with a stub client (no network)."""

from types import SimpleNamespace

import numpy as np
import pytest

from nearmiss.ladder import LadderVariant
from nearmiss.scoring import build


class StubClient:
    def __init__(self, text, stop_reason="end_turn"):
        self.text, self.stop_reason, self.requests = text, stop_reason, []
        self.messages = self

    def create(self, **kw):
        self.requests.append(kw)
        return SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking=""),
                     SimpleNamespace(type="text", text=self.text)],
            usage=SimpleNamespace(input_tokens=800, output_tokens=120),
            stop_reason=self.stop_reason, model=kw["model"])


def scorer(prompt, text, stop_reason="end_turn"):
    v = LadderVariant(variant_id=f"claude_{prompt}", backend="anthropic_vlm",
                      model="claude-opus-5-5", prompt=prompt)
    s = build(v)
    s._client = StubClient(text, stop_reason)
    return s


FRAMES = np.zeros((16, 32, 32, 3), np.uint8)


NAN = float("nan")


# Replies below are real Claude Opus 5.5 outputs from the raw-reply audit
# (lightly shortened), plus the edge cases they suggested.
@pytest.mark.parametrize("text,expected", [
    ("Yes", 1.0), ("No", 0.0), ("Answer: Yes", 1.0), ("**No**", 0.0),
    ("Final answer: no.", 0.0),
    ("**No.** The robot picks up the BBQ sauce, but in the last frame the bottle is tilted", 0.0),
    ("The robot completed the task: the salad dressing ends up in the basket.\n\n**Answer: Yes**", 1.0),
    ("The robot did not complete the task. In the final frames it carried the ketchup past", NAN),
    ("Not quite: the bowl is off the plate.", NAN),
    ("Answer: Yes. On reflection, Answer: No", NAN),
    ("The bowl rests on the plate and the gripper has let go.\n\nYes", 1.0),
    # Independent review's probes: a leading word must not override an
    # explicit answer, and conflicts are failures rather than guesses.
    ("No visible gap remains between the bowl and the plate.\n\nAnswer: Yes", NAN),
    ("No. The bowl is off the plate.\n\nAnswer: No", 0.0),
    ("Nothing indicates success here.", NAN),
])
def test_binary_readout(text, expected):
    s = scorer("binary", text)
    score, raw = s.score_episode(FRAMES, "put the bowl on the plate")
    assert (np.isnan(score) and np.isnan(expected)) or score == expected
    assert raw["readout"] == "parsed"


@pytest.mark.parametrize("text,rating", [
    ("4", 4), ("**4**\n\nThe robot reached the black bowl beside the plate, grasped it", 4),
    ("**Score: 3** — the robot made real progress.\n- **Frames 1–5:** The robot reaches", 3),
    ("**Score: 4**\n\nThe task looks mostly accomplished.\n- **Frames 1–2:** The bowl sits", 4),
    ("**Rating: 4.** The task appears largely accomplished.\n- **Frames 1–4:** The robot moves", 4),
    ("The black bowl was picked up and set down on the plate.\n\n5", 5),
    ("4/5", 4), ("4 out of 5", 4),
    ("The robot picked up the bowl and released it onto the plate.", None),
    ("Frames 1–2 show the approach; frame 5 shows the bowl on the plate.", None),
    ("1–2: the robot approaches the bowl", None),
    ("Score: 3. A rating of 5 would need a clean release. Rating: 5", None),
    # Independent review's probes.
    ("1. The robot grasps the bowl.\n2. It carries it over.\n\nI would give it a 3.", None),
    ("## 1. Assessment\nThe bowl ends near the plate.", None),
    ("Rating: 1-5 scale, I would say 4", None),
    ("A score 5 needs exact placement; this is close but not exact. **3**", None),
    ("A score 5 needs exact placement.\n\n**3**", 3),
    ("Rating: 4.5", None),
    ("**Rating: 4**\n\nThe bowl is on the plate.\n\n4", 4),
    ("**Rating: 4**\n\nThe bowl is on the plate.\n\n5", None),
])
def test_graded_readout(text, rating):
    s = scorer("zero_shot", text)
    score, _ = s.score_episode(FRAMES, "put the bowl on the plate")
    if rating is None:
        assert np.isnan(score)
    else:
        assert score == pytest.approx((rating - 1) / 4)


def test_request_shape_images_then_text_and_effort_pinned():
    s = scorer("binary", "Yes")
    s.score_episode(FRAMES, "put the bowl on the plate")
    req = s._client.requests[0]
    blocks = req["messages"][0]["content"]
    assert [b["type"] for b in blocks] == ["image"] * 8 + ["text"]
    assert blocks[0]["source"]["media_type"] == "image/jpeg"
    assert req["output_config"] == {"effort": "medium"}
    assert "temperature" not in req and "thinking" not in req
    assert s.usage == {"input_tokens": 800, "output_tokens": 120}


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_refusal_and_truncation_are_parse_failures(stop_reason):
    s = scorer("binary", "Yes", stop_reason)
    score, raw = s.score_episode(FRAMES, "x")
    assert np.isnan(score) and raw["parse_failure"]


def test_unparseable_is_nan_not_guessed():
    s = scorer("binary", "The bowl is near the plate.")
    score, raw = s.score_episode(FRAMES, "x")
    assert np.isnan(score) and raw["parse_failure"]


def test_call_cap_raises():
    s = scorer("binary", "Yes")
    s.max_calls = 1
    s.score_episode(FRAMES, "x")
    with pytest.raises(RuntimeError, match="call cap"):
        s.score_episode(FRAMES, "x")


def test_an_answer_in_its_own_text_block_is_not_glued_to_the_next_one():
    """Claude can send "No" and its explanation as separate text blocks; joined with "" they read "NoThe robot"."""
    from types import SimpleNamespace as NS
    from nearmiss.ladder import LadderVariant
    from nearmiss.scoring.claude import ClaudeVLMScorer
    v = LadderVariant(variant_id="c", backend="anthropic_vlm", model="claude-opus-5-5", prompt="binary_tol")
    sc = ClaudeVLMScorer(v, client=object())
    msg = NS(content=[NS(type="text", text="No"), NS(type="text", text="The robot dropped the can in front of the basket.")],
             usage=NS(input_tokens=1000, output_tokens=50), stop_reason="end_turn", model="claude-opus-5-5")
    score, raw = sc.parse_message(msg)
    assert score == 0.0 and not raw.get("parse_failure")


def test_a_leading_answer_glued_to_the_next_sentence_is_read_but_look_alikes_are_not():
    from nearmiss.scoring.claude import parse_answer
    yn, r5 = ("No", "Yes"), ("1", "2", "3", "4", "5")
    assert parse_answer("NoThe bowl never reaches the plate.", yn) == 0.0
    assert parse_answer("YesIn the final frame the can is in the basket.", yn) == 1.0
    assert parse_answer("4The robot placed the bowl near the plate.", r5) == 0.75
    for text in ("Nothing in the frames shows a release.", "NOTE: the frames are unclear.", "Yesterday's frames"):
        assert parse_answer(text, yn) is None
    assert parse_answer("NoThe robot failed.\nAnswer: Yes", yn) is None  # located answers must agree


def test_rate_this_phrases_and_answer_tags_are_labelled_answers_that_must_agree():
    from nearmiss.scoring.claude import parse_answer
    r5, yn = ("1", "2", "3", "4", "5"), ("No", "Yes")
    assert parse_answer("I'd rate this a **3**: the bowl was moved, but it is still held.\n\n<answer>3</answer>", r5) == 0.5
    assert parse_answer("I'd rate this a 4: the can was lowered into the basket.\n- **Release:** unclear", r5) == 0.75
    assert parse_answer("I rate this a **4**: probably placed.\n- **Final frame:** not visible", r5) == 0.75
    assert parse_answer("The sauce looks placed.\n\n<answer>5</answer>", r5) == 1.0
    assert parse_answer("I'd rate this a **3**: unclear.\n\n<answer>4</answer>", r5) is None  # disagreement
    assert parse_answer("I would rate this between 3 and 4.", r5) is None
    assert parse_answer("The bowl is on the plate.\n<answer>Yes</answer>", yn) == 1.0
    assert parse_answer("No. The can fell.\n<answer>Yes</answer>", yn) is None
