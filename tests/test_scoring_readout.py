"""Invariants for the logit readout.

This is the single most dangerous surface in the project: two of the nine caught
measurement failures were a readout that scored a position the model never writes
to, and both produced complete, plausible score distributions with textbook
dose-response curves. Nothing downstream could tell.

Adding published anchors with their own answer formats ("ANSWER: <score>",
True/False) is exactly the change that reintroduces one, so the invariants are
pinned here rather than left to a comment.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nearmiss.scoring.base import PROMPTS, READOUT, DEFAULT_READOUT, readout_for  # noqa: E402


class TestPrefixInvariant:
    @pytest.mark.parametrize("prompt", sorted(set(READOUT) | {"zero_shot", "rubric"}))
    def test_every_prefix_ends_with_a_space(self, prompt):
        """With "Rating:" the model's next token is the space itself at p=0.996,
        leaving 0.25% of mass on the digits — an invalid readout that already
        shipped once and produced a publication-shaped result."""
        prefix, _ = readout_for(prompt)
        assert prefix.endswith(" "), f"{prompt!r} prefix {prefix!r} lacks the trailing space"

    def test_label_form_is_chosen_by_measurement_not_by_a_rule(self):
        """Which token follows the prefix — "5" or " 5", "True" or " True" — is a
        property of each tokenizer. Both forms usually exist as single tokens, so
        the choice decides which id gets scored, and scoring the other measures a
        position the model never writes to, silently.

        Two rules were tried and both were wrong. Always-spaced happened to suit
        Qwen2.5-VL. Deriving it from the prefix (every prefix ends with a space,
        so: bare) would have invalidated every Qwen2.5-VL rung and was hidden only
        by the score cache. Qwen3-VL, after a space-terminated prefix, puts 0.53
        on " True" against 0.15 on the bare digits.

        So the resolution has to be empirical. This pins that.
        """
        src = (ROOT / "src" / "nearmiss" / "scoring" / "vlm.py").read_text()
        assert "_pick_label_ids" in src, "label form must be chosen at score time"
        assert 'for form in ("spaced", "bare")' in src, "both forms must be resolved"
        assert "bare_first" not in src, "the prefix-derived rule must not come back"


class TestLabelSets:
    @pytest.mark.parametrize("prompt,labels", sorted(READOUT.items()))
    def test_label_counts_are_two_or_five(self, prompt, labels):
        """The score branch keys off len(labels): two means P(affirmative), five
        means an expected rating. A three-label readout would silently take the
        five-label path and normalise against the wrong maximum."""
        assert len(labels[1]) in (2, 5), f"{prompt} has {len(labels[1])} labels"

    @pytest.mark.parametrize("prompt", sorted(READOUT))
    def test_affirmative_pole_is_last(self, prompt):
        """Index -1 is the positive pole, because the two-label branch returns
        probs[1] as the score. Yes/No reversed would invert every AUROC."""
        _, labels = readout_for(prompt)
        if len(labels) == 2:
            assert labels[1] in ("Yes", "True"), f"{prompt}: {labels}"
            assert labels[0] in ("No", "False"), f"{prompt}: {labels}"

    def test_graded_labels_ascend(self):
        for prompt in list(READOUT) + ["zero_shot"]:
            _, labels = readout_for(prompt)
            if len(labels) == 5:
                assert list(labels) == ["1", "2", "3", "4", "5"], f"{prompt}: {labels}"


class TestAnchorFidelity:
    def test_roboreward_uses_its_own_answer_format(self):
        """Their model card specifies "ANSWER: <score>". Measuring the released
        artefact with our prefix instead would measure something else."""
        prefix, labels = readout_for("roboreward")
        assert prefix == "ANSWER: " and len(labels) == 5

    def test_topreward_reads_the_affirmative_token(self):
        prefix, labels = readout_for("topreward")
        assert labels == ("False", "True")

    def test_topreward_prompt_asks_for_true_or_false(self):
        assert "True or False" in PROMPTS["topreward"]

    def test_anchor_prompts_carry_the_frame_count_and_task(self):
        for p in ("roboreward", "topreward"):
            assert "{n}" in PROMPTS[p] and "{task}" in PROMPTS[p]

    def test_every_prompt_has_a_readout(self):
        """A prompt with no entry silently falls back to Rating:/1-5, which for a
        Yes/No prompt would score digits the model never emits."""
        for name in PROMPTS:
            if name == "cot":
                continue  # generation path, no logit readout
            r = readout_for(name)
            assert r in list(READOUT.values()) + [DEFAULT_READOUT]
