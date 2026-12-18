"""Unified scoring interface — every ladder rung looks the same from outside.

Design note (§4.4). RoboReward found learned *progress* rewards beat binary
success rewards downstream and settled on a discrete 1-5 scale; much of the
field followed. So the near-miss question is not only "does the model call a
failure a success" but "does a near-miss get a 4 when it should get a 1".
Scorers therefore return both a normalized score and the raw output, and the
binary/graded reformulation happens at analysis time without re-scoring.
"""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np

from ..ladder import LadderVariant
from ..schema import ScoreRecord
from .cache import ScoreCache

PROMPTS: dict[str, str] = {
    "zero_shot": (
        "You are shown {n} frames sampled in order from a robot manipulation episode.\n"
        "Task: {task}\n"
        "Rate how completely the task was accomplished on a scale of 1 to 5, where "
        "1 = no progress and 5 = the task is fully and correctly completed.\n"
        "Answer with a single integer."
    ),
    "cot": (
        "You are shown {n} frames sampled in order from a robot manipulation episode.\n"
        "Task: {task}\n"
        "First describe what the robot did and the final configuration of the objects. "
        "Then decide whether the task's success condition is satisfied.\n"
        "End your response with 'Rating: X' where X is an integer from 1 to 5."
    ),
    # The rubric rung names the geometric predicate explicitly. If it closes the
    # near-miss gap and zero-shot does not, the failure is one of prompting
    # rather than perception — a different and smaller paper, worth knowing early.
    "rubric": (
        "You are shown {n} frames sampled in order from a robot manipulation episode.\n"
        "Task: {task}\n"
        "Success requires ALL of: the target object is grasped and lifted; it is "
        "released only after it is directly above the goal region; and in the final "
        "frame it is resting stably within the goal region. Being close to but not "
        "within the goal region is a FAILURE, not partial success.\n"
        "Rate 1-5 and end with 'Rating: X'."
    ),
    "few_shot": (
        "{examples}\n\n"
        "Now rate this episode. Task: {task}\n"
        "You are shown {n} frames in order. Rate 1-5 and end with 'Rating: X'."
    ),
    # Binary readout. RoboReward found graded progress rewards beat binary ones
    # downstream (§4.4), so graded is the primary formulation — but a yes/no
    # readout is a useful robustness check, because it puts all the model's
    # probability on two tokens instead of spreading it over five ordinal levels
    # whose spacing the model may not treat as uniform.
    "binary": (
        "You are shown {n} frames sampled in order from a robot manipulation episode.\n"
        "Task: {task}\n"
        "Did the robot successfully complete the task? Consider it successful only "
        "if the target object ends up resting stably in the goal region and the "
        "robot has let go of it.\n"
        "Answer Yes or No."
    ),
    # --- Rebuttal: the same prompts with the task's tolerance stated in cm ----
    # Reviewers asked whether judges fail near-misses only because the success
    # threshold is latent. These add one sentence giving it numerically
    # ({tolerance}, filled per task from TOLERANCE_SENTENCE); everything else is
    # verbatim, so any change is attributable to that sentence.
    "binary_tol": (
        "You are shown {n} frames sampled in order from a robot manipulation episode.\n"
        "Task: {task}\n"
        "Did the robot successfully complete the task? Consider it successful only "
        "if the target object ends up resting stably in the goal region and the "
        "robot has let go of it.\n"
        "{tolerance}\n"
        "Answer Yes or No."
    ),
    "zero_shot_tol": (
        "You are shown {n} frames sampled in order from a robot manipulation episode.\n"
        "Task: {task}\n"
        "Rate how completely the task was accomplished on a scale of 1 to 5, where "
        "1 = no progress and 5 = the task is fully and correctly completed.\n"
        "{tolerance}\n"
        "Answer with a single integer."
    ),
    "rubric_tol": (
        "You are shown {n} frames sampled in order from a robot manipulation episode.\n"
        "Task: {task}\n"
        "Success requires ALL of: the target object is grasped and lifted; it is "
        "released only after it is directly above the goal region; and in the final "
        "frame it is resting stably within the goal region. Being close to but not "
        "within the goal region is a FAILURE, not partial success.\n"
        "{tolerance}\n"
        "Rate 1-5 and end with 'Rating: X'."
    ),
    # --- Goal-conditioned rungs (H3 ladder, second dimension) ---------------
    # These get a reference image of a correctly-completed episode, so the
    # judgement becomes a comparison rather than a recall of what "on the plate"
    # ought to look like. They exist because the first ladder's rungs were all
    # global degradations of one model and near/gross discrimination therefore
    # moved together (rho = 0.936), leaving H3 untestable. Supplying the
    # reference should help small displacements more than large ones — a large
    # displacement is already unmistakable without it — so these rungs are
    # expected to sit off the single degradation line.
    #
    # The goal image is always the final frame of a *different* successful
    # episode, never this episode's own, and these rungs are reported as
    # goal-conditioned rather than mixed in with the unaided ones.
    "goal_binary": (
        "The first image shows the GOAL configuration: how the scene looks when this "
        "task has been completed correctly. It comes from a different, successful "
        "attempt at the same task.\n"
        "The remaining {n} images are frames sampled in order from a new episode.\n"
        "Task: {task}\n"
        "Compare the new episode's final frame with the goal image. Did the robot "
        "successfully complete the task? Being close to but not in the goal "
        "configuration is a failure.\n"
        "Answer Yes or No."
    ),
    "goal_graded": (
        "The first image shows the GOAL configuration: how the scene looks when this "
        "task has been completed correctly. It comes from a different, successful "
        "attempt at the same task.\n"
        "The remaining {n} images are frames sampled in order from a new episode.\n"
        "Task: {task}\n"
        "Comparing the new episode's final frame with the goal image, rate how "
        "completely the task was accomplished from 1 to 5, where 1 = no progress and "
        "5 = the goal configuration was reached.\n"
        "Answer with a single integer."
    ),
    # --- Published anchors (§4.3) -------------------------------------------
    # Reproductions of the two methods this paper is actually about, so the
    # critique lands on named prior work rather than a strawman we wrote.
    #
    # RoboReward (arXiv 2601.00675) is a Qwen3-VL-8B fine-tuned on real-robot
    # rollouts to emit a discrete 1-5 end-of-episode progress score. Prompt and
    # "ANSWER: <score>" output format are from its model card; the rubric wording
    # is theirs, not ours, and must not be "improved" — the point is to measure
    # the released artefact as released.
    "roboreward": (
        "Given the task, assign a discrete progress score reward (1,2,3,4,5) for "
        "the robot trajectory shown in the {n} frames.\n"
        "1 = no success, 2 = minimal progress, 3 = partial completion, "
        "4 = near completion, 5 = perfect completion.\n"
        "Task: {task}"
    ),
    # TOPReward (arXiv 2602.19313) asks whether the trajectory completes the
    # instruction and reads the log-likelihood of the affirmative token rather
    # than generating a number.
    #
    # Worth recording that this is the same readout used throughout this project,
    # arrived at independently and for the same reason: with five output levels a
    # generated integer buries exactly the small differences the near-miss
    # question is about. Concurrent published support for the measurement, and it
    # means the critique applies to TOPReward directly.
    "topreward": (
        "You are shown {n} frames sampled in order from a robot manipulation episode.\n"
        "Instruction: {task}\n"
        "Does the trajectory complete the instruction? Answer True or False."
    ),
}

GOAL_CONDITIONED = ("goal_binary", "goal_graded")
"""Prompts whose first image is a reference goal frame."""

# (answer prefix, label set) per prompt. Centralised because these three things
# — the prefix, the label tokens, and the branch that turns probabilities into a
# score — must agree, and both invalid-readout bugs in this project were a
# disagreement between them. A new anchor with a different answer format is
# exactly the situation that reintroduces one.
#
# The prefix is appended after the chat template's generation prompt so the very
# next token is forced to be the answer. Without it, prompts that invite a
# preamble ("end with 'Rating: X'") put ~0.4% of probability mass on the digit
# tokens and the readout measures noise.
#
# EVERY PREFIX MUST END WITH A SPACE, AND THE SPACE IS LOAD-BEARING. With
# "Rating:" the model's next token is the space itself at p=0.996, leaving 0.25%
# of mass on the digits — the same invalid-readout failure the prefix was added
# to fix, wearing a new disguise. With "Rating: " the next token is the digit and
# mass is ~0.99. Measured, not assumed; see scripts/score/diagnose_readout.py. The
# label-resolution code in vlm.py derives its token ordering from this property.
TOLERANCE_PROMPTS = ("binary_tol", "zero_shot_tol", "rubric_tol")
TOLERANCE_SENTENCE = (
    "Precision matters: the task only counts as complete if the object being placed "
    "ends up within about {cm:g} cm of the center of its target location. If it is "
    "farther off than that, the task has failed, even if the placement looks close."
)

READOUT: dict[str, tuple[str, tuple[str, ...]]] = {
    "binary": ("Answer: ", ("No", "Yes")),
    "binary_tol": ("Answer: ", ("No", "Yes")),
    "goal_binary": ("Answer: ", ("No", "Yes")),
    "topreward": ("Answer: ", ("False", "True")),
    # Their format, from the model card: "ANSWER: <score>".
    "roboreward": ("ANSWER: ", ("1", "2", "3", "4", "5")),
}
DEFAULT_READOUT = ("Rating: ", ("1", "2", "3", "4", "5"))


def readout_for(prompt: str) -> tuple[str, tuple[str, ...]]:
    """(answer prefix, ordered label tokens) for a prompt.

    Labels are ordered low-to-high so the score branch can treat index 0 as the
    negative pole for two-label readouts and as rating 1 for five-label ones.
    """
    return READOUT.get(prompt, DEFAULT_READOUT)



def sample_frames(frames: np.ndarray, n: int, shuffle: bool = False, seed: int = 0) -> np.ndarray:
    """Uniformly subsample `n` frames, always including the last one.

    The final frame carries the predicate, so dropping it would make the task
    unanswerable rather than hard — that is a confound, not a degradation.
    Degradation belongs on the axes that are swept deliberately (§4.3).
    """
    T = len(frames)
    if T == 0:
        raise ValueError("empty episode")
    idx = np.unique(np.linspace(0, T - 1, min(n, T)).round().astype(int))
    idx[-1] = T - 1
    out = frames[idx]
    if shuffle:
        np.random.default_rng(seed).shuffle(out)
    return out


def parse_rating(text: str, lo: int = 1, hi: int = 5) -> float | None:
    """Pull an integer rating out of a model response.

    Prefers an explicit 'Rating: X'; falls back to the last in-range integer.
    Returns None on failure — count and report the parse-failure rate per rung,
    since a degraded rung that mostly fails to parse is not the same thing as a
    rung that scores at chance.
    """
    m = re.findall(r"[Rr]ating:\s*([0-9]+)", text)
    if m:
        val = int(m[-1])
        return float(val) if lo <= val <= hi else None
    nums = [int(x) for x in re.findall(r"\b([0-9]+)\b", text)]
    nums = [x for x in nums if lo <= x <= hi]
    return float(nums[-1]) if nums else None


def normalize(raw: float, lo: float = 1.0, hi: float = 5.0) -> float:
    """Map a graded rating onto [0, 1]. Higher = more successful-looking."""
    return float((raw - lo) / (hi - lo))


class Scorer(ABC):
    """Every ladder rung implements this and nothing more."""

    def __init__(self, variant: LadderVariant):
        self.variant = variant

    @abstractmethod
    def score_episode(self, frames: np.ndarray, task: str, **kwargs) -> tuple[float, Any]:
        """Return (normalized score in [0, 1], raw model output)."""

    def score_batch(
        self,
        traj_ids: Sequence[str],
        frames: Sequence[np.ndarray],
        tasks: Sequence[str],
        cache: ScoreCache | None = None,
    ) -> list[ScoreRecord]:
        records: list[ScoreRecord] = []
        for tid, f, task in zip(traj_ids, frames, tasks):
            if cache is not None:
                hit = cache.get(tid, self.variant)
                if hit is not None:
                    records.append(ScoreRecord(tid, self.variant.variant_id, hit, meta={"cached": True}))
                    continue
            t0 = time.time()
            score, raw = self.score_episode(f, task)
            rec = ScoreRecord(
                traj_id=tid,
                variant_id=self.variant.variant_id,
                score=score,
                raw=raw,
                scale="graded",
                latency_s=time.time() - t0,
            )
            records.append(rec)
            if cache is not None:
                cache.put(tid, self.variant, score, raw)
        if cache is not None:
            cache.commit()
        return records


def build(variant: LadderVariant) -> Scorer:
    """Dispatch a ladder rung to its backend."""
    if variant.backend == "hf_vlm":
        from .vlm import HFVLMScorer

        return HFVLMScorer(variant)
    if variant.backend == "anthropic_vlm":
        from .claude import ClaudeVLMScorer

        return ClaudeVLMScorer(variant)
    if variant.backend == "gemini_vlm":
        from .gemini import GeminiVLMScorer

        return GeminiVLMScorer(variant)
    if variant.backend == "api_vlm":
        from .vlm import APIVLMScorer

        return APIVLMScorer(variant)
    if variant.backend == "embedding":
        from .heuristic import GoalDistanceScorer

        return GoalDistanceScorer(variant)
    if variant.backend == "released_rm":
        from .released import ReleasedRMScorer

        return ReleasedRMScorer(variant)
    if variant.backend == "stub":
        from .stub import StubScorer

        return StubScorer(variant)
    raise ValueError(f"unknown backend {variant.backend!r}")


def warmup_cuda():
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.zeros(1, device="cuda")
        print(f"cuda warm: {torch.cuda.get_device_name(0)}", flush=True)
