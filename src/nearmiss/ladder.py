"""The reward-model capability ladder (§4.3).

The unit of analysis for H3 is the reward model, so the sample size is the
number of reward models. A grab bag of four or five off-the-shelf models gives
a correlation on four or five points. This module generates 15-20 variants
spanning a wide quality range *by construction*, including deliberately
degraded rungs — spread along the x-axis is the requirement, and a systematically
weakened model is a legitimate point on the curve.

Build this before writing any scoring code: the ladder determines the shape of
the harness.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path
from typing import Any, Iterable

import yaml


@dataclass(frozen=True)
class LadderVariant:
    """One rung. `variant_id` is the join key against ScoreRecord."""

    variant_id: str
    backend: str  # "hf_vlm" | "api_vlm" | "embedding" | "released_rm"
    model: str
    prompt: str = "zero_shot"  # zero_shot | cot | few_shot | rubric
    n_frames: int = 8
    self_consistency_k: int = 1
    temperature: float = 0.0
    # Deliberate degradation (§4.3)
    shuffle_frames: bool = False
    resolution: int | None = None  # None = native
    # Goal-region window, as a fraction of the frame's short side (None = full
    # frame). This is the ladder's *second dimension*, added after the first
    # sweep found near-miss and gross-failure discrimination ranking identically
    # (rho = 0.936) because every rung was a global degradation of one model.
    # Tightening the window saturates on large displacements while staying
    # sensitive to small ones, so crop rungs trade gross discrimination for
    # near-miss discrimination instead of losing both together — see
    # nearmiss.crop and tests/test_crop.py::TestSaturation.
    crop_frac: float | None = None
    scale_family: str | None = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def cache_key_parts(self) -> tuple:
        """What actually changes the model's output.

        Rungs differing only in prompt or frame budget share footage, so the
        trajectory cache is keyed separately from this (§7, cache by episode).
        """
        return (
            self.backend,
            self.model,
            self.prompt,
            self.n_frames,
            self.self_consistency_k,
            self.temperature,
            self.shuffle_frames,
            self.resolution,
            self.crop_frac,
        )

    @property
    def goal_conditioned(self) -> bool:
        """Whether the rung is given privileged information about where the goal
        is — a reference image, a goal-region window, or both.

        Reported as a rung attribute rather than folded into the quality axis:
        these are a different *class* of reward model, not better or worse
        versions of the unaided ones, and the H3 analysis says so explicitly.
        """
        return self.crop_frac is not None or self.prompt.startswith("goal_") or self.backend == "embedding"


def default_ladder() -> list[LadderVariant]:
    """The pilot ladder as first specified in §4.3, still used by the H1/H2 scoring
    scripts. The ladders actually swept over the scripted pools follow below.

    Heavily degraded rungs may collapse to chance on both axes and cluster
    uselessly at the origin — overshoot the count.
    """
    v: list[LadderVariant] = []

    # --- Scale: same family, three sizes. The 32B rung is optional (§7). ---
    for size in ("3B", "7B", "32B"):
        v.append(
            LadderVariant(
                variant_id=f"qwen25vl_{size.lower()}_zs",
                backend="hf_vlm",
                model=f"Qwen/Qwen2.5-VL-{size}-Instruct",
                scale_family="qwen2.5-vl",
                notes="scale rung" + (" — drop first if throughput binds" if size == "32B" else ""),
            )
        )

    # --- Prompting, held at 7B so the axis is isolated. ---
    for prompt in ("cot", "few_shot", "rubric"):
        v.append(
            LadderVariant(
                variant_id=f"qwen25vl_7b_{prompt}",
                backend="hf_vlm",
                model="Qwen/Qwen2.5-VL-7B-Instruct",
                prompt=prompt,
                scale_family="qwen2.5-vl",
            )
        )

    # --- Frame budget. 8 is the default above, so 1/2/4/16 here. ---
    # f1 is the diagnostic rung: the final frame alone carries the success
    # predicate, so it separates "cannot see the end configuration" from
    # "cannot integrate the trajectory". If near-miss discrimination is no worse
    # at 1 frame than at 8, the failure is perceptual rather than temporal.
    for nf in (1, 2, 4, 16):
        v.append(
            LadderVariant(
                variant_id=f"qwen25vl_7b_f{nf}",
                backend="hf_vlm",
                model="Qwen/Qwen2.5-VL-7B-Instruct",
                n_frames=nf,
                scale_family="qwen2.5-vl",
                notes="final frame only — diagnostic" if nf == 1 else "",
            )
        )

    # --- Aggregation: self-consistency needs temperature > 0 to differ. ---
    for k in (4, 8):
        v.append(
            LadderVariant(
                variant_id=f"qwen25vl_7b_sc{k}",
                backend="hf_vlm",
                model="Qwen/Qwen2.5-VL-7B-Instruct",
                self_consistency_k=k,
                temperature=0.7,
                scale_family="qwen2.5-vl",
            )
        )

    # --- Deliberate degradation. These are load-bearing, not filler. ---
    v += [
        LadderVariant(
            variant_id="qwen25vl_7b_hot",
            backend="hf_vlm",
            model="Qwen/Qwen2.5-VL-7B-Instruct",
            temperature=1.5,
            scale_family="qwen2.5-vl",
            notes="degraded: temperature",
        ),
        LadderVariant(
            variant_id="qwen25vl_7b_shuf",
            backend="hf_vlm",
            model="Qwen/Qwen2.5-VL-7B-Instruct",
            shuffle_frames=True,
            scale_family="qwen2.5-vl",
            notes="degraded: destroys temporal order — should hurt progress scoring most",
        ),
        LadderVariant(
            variant_id="qwen25vl_7b_lowres",
            backend="hf_vlm",
            model="Qwen/Qwen2.5-VL-7B-Instruct",
            resolution=112,
            scale_family="qwen2.5-vl",
            notes="degraded: resolution — the rung most likely to kill near-miss discrimination",
        ),
    ]

    # --- Off-the-shelf anchors. TODO(§4.3): confirm TopReward weights released. ---
    v += [
        LadderVariant(variant_id="roboreward", backend="released_rm", model="roboreward", notes="anchor"),
        LadderVariant(
            variant_id="topreward",
            backend="released_rm",
            model="topreward",
            notes="anchor — TODO confirm weights released",
        ),
        LadderVariant(
            variant_id="gpt4o",
            backend="api_vlm",
            model="gpt-4o",
            notes="anchor — cost-capped",
        ),
        LadderVariant(variant_id="gemini", backend="api_vlm", model="gemini-2.0-flash", notes="anchor — cost-capped"),
    ]

    # --- Heuristic floor. Not filler: if this matches a 7B VLM on near-miss
    # discrimination, that is a headline result on its own (§4.3). Day one. ---
    v += [
        LadderVariant(
            variant_id="dinov2_goaldist",
            backend="embedding",
            model="facebook/dinov2-base",
            notes="heuristic floor: goal-image embedding distance",
        ),
        LadderVariant(
            variant_id="siglip_goaldist",
            backend="embedding",
            model="google/siglip-base-patch16-224",
            notes="heuristic floor",
        ),
    ]

    return v


def grid(**axes: Iterable) -> list[dict]:
    """Cartesian product helper for ad-hoc ladder extensions."""
    keys = list(axes)
    return [dict(zip(keys, combo)) for combo in product(*(axes[k] for k in keys))]


def save(variants: list[LadderVariant], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"variants": [asdict(v) for v in variants]}, sort_keys=False))


def load(path: str | Path) -> list[LadderVariant]:
    data = yaml.safe_load(Path(path).read_text())
    return [LadderVariant(**d) for d in data["variants"]]


# ---------------------------------------------------------------------------
# The swept ladders. `ladder()` and `crop_ladder()` are the constructed rungs,
# `anchor_ladder()` the released reward models, `lineage_ladder()` and
# `lineage_prompt_sweep()` the non-Qwen judges, `frame_budget_control()` the
# long-horizon frame-count control.

Q7 = "Qwen/Qwen2.5-VL-7B-Instruct"
Q3 = "Qwen/Qwen2.5-VL-3B-Instruct"

# Published anchors (§4.3). The proposal listed these as TODO pending released
# weights; they are released now, and they matter more than any general VLM
# because they are what the paper is actually about.
RR8 = "teetone/RoboReward-8B"          # Qwen3-VL-8B fine-tuned on real-robot rollouts
Q3VL8 = "Qwen/Qwen3-VL-8B-Instruct"    # TOPReward's primary backbone

# Judges from genuinely different base families. Everything else in this file
# descends from Qwen: RoboReward-8B is Qwen3-VL, and Molmo2 -- which we tried and
# could not load -- pairs a Qwen3 LLM with a SigLIP-2 tower, so it would not have
# closed the gap even had it worked.
PIXTRAL = "mistral-community/pixtral-12b"          # Mistral
SMOLVLM2 = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"  # Llama, 2.2B
IDEFICS3 = "HuggingFaceM4/Idefics3-8B-Llama3"      # Llama, 8B
GLM4V = "THUDM/GLM-4.1V-9B-Thinking"               # GLM


def lineage_ladder() -> list[LadderVariant]:
    """Non-Qwen judges, for the one limitation the anchors could not address.

    The headline results are about reward models for robotics, and the
    purpose-trained ones are all Qwen derivatives, so "is this a Qwen fact?" was
    a fair objection with no answer available from the anchors alone. These two
    answer it: Pixtral is Mistral-based, SmolVLM2 is Llama-based, both ungated
    and both native transformers architectures rather than custom remote code --
    which is precisely what made Molmo2 unloadable under transformers 5.x.

    The task-variance decomposition already weakened this objection: if judge
    identity explains 6% of the variance in near-miss discrimination, the choice
    of backbone was never carrying the result. These rungs test that directly
    rather than arguing it.
    """
    return [
        LadderVariant(variant_id="pixtral_binary", backend="hf_vlm", model=PIXTRAL,
                      prompt="binary", notes="Mistral lineage"),
        # Graded, not binary: asked "Answer: Yes or No" SmolVLM2 puts 1.4% of its
        # mass on Yes/No and 0.59 on the digit "1". Same shape as RoboReward-8B,
        # which is also locked to a numeric output. Under the graded prompt mass
        # is 0.99.
        #
        # It is also the first judge here whose answer token is the BARE form --
        # every Qwen model wants the space-prefixed one. Any static rule about
        # prefixes and spaces would have silently mis-scored one family or the
        # other; the form is resolved by measurement for exactly this reason.
        LadderVariant(variant_id="smolvlm2_graded", backend="hf_vlm", model=SMOLVLM2,
                      prompt="zero_shot", notes="Llama lineage"),
    ]


def lineage_prompt_sweep() -> list[LadderVariant]:
    """Give the non-Qwen judges the same number of chances the Qwen ones got.

    Concluding "Pixtral cannot do this" from a single prompt would be unfair and
    a reviewer would say so: the Qwen family was tried with five prompts across
    this project, and prompt fit has already been worth a lot twice --
    RoboReward-8B scores better under our prompt than its own published one, and
    SmolVLM2 went from 1.4% answer-token mass to 99% purely by switching binary
    to graded.

    The frame-budget rungs test a specific hypothesis rather than casting about.
    Asked to describe eight frames of a moving object, Pixtral reports their
    contents correctly and then says the object "appears to be stationary in each
    frame" -- it sees the images and does not compare across them. If that is the
    failure, then a judge asked about the final frame alone, where the success
    predicate actually lives, should recover. If it stays at chance even on one
    frame, the capability is genuinely absent and the earlier claim stands.
    """
    v = []
    for prompt in ("zero_shot", "rubric", "topreward"):
        v.append(LadderVariant(variant_id=f"pixtral_{prompt}", backend="hf_vlm",
                               model=PIXTRAL, prompt=prompt))
    for nf in (1, 2):
        v.append(LadderVariant(variant_id=f"pixtral_binary_f{nf}", backend="hf_vlm",
                               model=PIXTRAL, prompt="binary", n_frames=nf))
        v.append(LadderVariant(variant_id=f"smolvlm2_graded_f{nf}", backend="hf_vlm",
                               model=SMOLVLM2, prompt="zero_shot", n_frames=nf))
    v.append(LadderVariant(variant_id="smolvlm2_rubric", backend="hf_vlm",
                           model=SMOLVLM2, prompt="rubric"))

    # Idefics3 is Llama-based at 8B against SmolVLM2's 2.2B -- a controlled test
    # of whether that model's chance-level performance was size or family.
    for prompt in ("rubric", "binary", "topreward"):
        v.append(LadderVariant(variant_id=f"idefics3_{prompt}", backend="hf_vlm",
                               model=IDEFICS3, prompt=prompt))

    # GLM-4.1V is a fourth family and the only model probed so far that
    # perceives motion across frames -- asked to describe eight frames of a
    # moving square it reports the square moving, where Pixtral called it
    # stationary and Idefics3 and SmolVLM2 called it centred.
    #
    # It is also a *thinking* model, which makes the forced-answer readout
    # suspect in a way the mass guard cannot catch: its binary readout fails
    # outright (1.18% mass, it wants to emit <think> first), and under the rubric
    # prompt mass is 0.9998 with a score of 0.0125 -- a reflexive "1" emitted
    # before any reasoning. High mass means the model is answering at that
    # position; it does not mean the answer reflects a judgement. Whether this
    # rung discriminates at all is therefore an empirical question, and a flat
    # score distribution here should be read as a readout limitation rather than
    # as a capability result.
    v.append(LadderVariant(variant_id="glm4v_rubric", backend="hf_vlm",
                           model=GLM4V, prompt="rubric"))
    return v


def anchor_ladder() -> list[LadderVariant]:
    """Released reward models and published methods, measured as released.

    Why these and not GPT-4o: the claim under test is about reward models for
    robotics, and these are the artefacts the field actually uses. RoboReward-8B
    is the state of the art purpose-trained one; TOPReward is the published
    zero-shot method. A general-purpose API model is a weaker anchor for this
    argument than either.

    A caveat that has to be stated rather than buried: the field has converged on
    Qwen backbones. RoboReward-8B is Qwen3-VL-8B, and Molmo2-8B pairs a Qwen3 LLM
    with a SigLIP-2 tower. So these rungs broaden the *class* of judge — purpose
    trained, differently trained, differently prompted — without fully escaping
    the base family. Escaping it needs a genuinely separate lineage, which
    remains open.
    """
    return [
        # The released artefact, with its own prompt and its own "ANSWER: <score>"
        # format. Deliberately not "improved" — measuring it as shipped is the
        # entire point.
        LadderVariant(variant_id="roboreward8b", backend="hf_vlm", model=RR8,
                      prompt="roboreward", notes="anchor: purpose-trained robot RM"),
        # Same released model, our prompt, so "is the weakness the model or the
        # prompt" is answerable rather than arguable.
        #
        # Graded, not binary. The binary version was tried and the readout guard
        # rejected it: asked "Answer: Yes or No", RoboReward-8B puts 1.15% of its
        # mass on Yes/No and ~93% on the digits 1-5. The fine-tuning has locked it
        # to its trained output format tightly enough that it cannot be asked a
        # yes/no question at all — a finding about the released artefact, and the
        # reason this control shares its output space instead of ours.
        LadderVariant(variant_id="roboreward8b_ours", backend="hf_vlm", model=RR8,
                      prompt="zero_shot", notes="anchor: RoboReward weights, our graded prompt"),
        # TOPReward is a method, not a checkpoint: frozen VLM, log-likelihood of
        # the affirmative token. Reproduced on its own primary backbone.
        LadderVariant(variant_id="topreward_q3vl8", backend="hf_vlm", model=Q3VL8,
                      prompt="topreward", notes="anchor: TOPReward method"),
        LadderVariant(variant_id="q3vl8_binary", backend="hf_vlm", model=Q3VL8,
                      prompt="binary", notes="Qwen3-VL base, our readout"),
    ]


# Goal-region window fractions. 1.0 is the full frame; below ~0.4 the synthetic
# saturation check flips the ordering so near-misses look *worse* than gross
# failures (tests/test_crop.py::TestSaturation prints the curve).
CROP_FRACS = (0.7, 0.5, 0.35, 0.25, 0.15)


def crop_ladder() -> list[LadderVariant]:
    """The second dimension (H3).

    The first sweep's 17 rungs were all global degradations of one model family,
    so near-miss and gross-failure AUROC ranked identically (rho = 0.936) and the
    dissociation could not be tested at all — with predictors that collinear, no
    ladder size helps, because Spearman sees rank and not rate. These rungs move
    along a different axis: a tight goal-region window saturates on large
    displacements while staying sensitive to small ones, so it trades gross
    discrimination for near-miss discrimination rather than losing both.

    The embedding rungs are the dense part of the sweep because they are nearly
    free — a frozen encoder over 541 final frames is seconds, against ~10 minutes
    for a 7B VLM rung — and because the saturation argument is cleanest without a
    language model in the loop.
    """
    v = []
    for enc, tag in (("facebook/dinov2-base", "dinov2"), ("google/siglip-base-patch16-224", "siglip")):
        for f in CROP_FRACS:
            v.append(LadderVariant(variant_id=f"{tag}_crop{int(f*100)}", backend="embedding",
                                   model=enc, crop_frac=f))
    # Give the VLM the same privileged information the encoders already had, so
    # the frozen-encoder-matches-7B comparison is finally like for like: until
    # now the encoders got a goal image and the VLM did not.
    for prompt in ("goal_binary", "goal_graded"):
        v.append(LadderVariant(variant_id=f"7b_{prompt}", backend="hf_vlm", model=Q7, prompt=prompt))
    v += [
        LadderVariant(variant_id="7b_goal_binary_crop35", backend="hf_vlm", model=Q7,
                      prompt="goal_binary", crop_frac=0.35),
        LadderVariant(variant_id="7b_binary_crop35", backend="hf_vlm", model=Q7,
                      prompt="binary", crop_frac=0.35),
        LadderVariant(variant_id="7b_binary_crop15", backend="hf_vlm", model=Q7,
                      prompt="binary", crop_frac=0.15),
        LadderVariant(variant_id="3b_goal_binary", backend="hf_vlm", model=Q3, prompt="goal_binary"),
    ]
    return v


def frame_budget_control() -> list[LadderVariant]:
    """Is the long-horizon collapse a judge property or our frame budget?

    On libero_10 every VLM judge sits near chance on both failure bands, which
    would be a strong claim -- these are multi-stage tasks and the anchors are
    progress models built for exactly this. But long-horizon episodes are far
    longer in wall-clock than the single-stage ones, and all rungs above see 8
    uniformly sampled frames. Eight frames of a two-stage task may simply not
    contain the evidence, in which case the collapse is our measurement rather
    than their capability.

    Generation stored 16 frames per episode (KEEP_FRAMES), so 16 is the ceiling
    available without regenerating physics. If doubling the budget lifts these
    judges, the libero_10 result is an artefact and must be reported as one.
    """
    return [
        LadderVariant(variant_id="roboreward8b_f16", backend="hf_vlm", model=RR8,
                      prompt="roboreward", n_frames=16),
        LadderVariant(variant_id="topreward_q3vl8_f16", backend="hf_vlm", model=Q3VL8,
                      prompt="topreward", n_frames=16),
        LadderVariant(variant_id="q3vl8_binary_f16", backend="hf_vlm", model=Q3VL8,
                      prompt="binary", n_frames=16),
        LadderVariant(variant_id="7b_binary_f16", backend="hf_vlm", model=Q7,
                      prompt="binary", n_frames=16),
    ]


def ladder() -> list[LadderVariant]:
    """17 rungs. Spread comes from scale, prompt, frame budget and degradation."""
    v = []
    for mid, tag in ((Q7, "7b"), (Q3, "3b")):
        v += [
            LadderVariant(variant_id=f"{tag}_zs", backend="hf_vlm", model=mid),
            LadderVariant(variant_id=f"{tag}_binary", backend="hf_vlm", model=mid, prompt="binary"),
            LadderVariant(variant_id=f"{tag}_f2", backend="hf_vlm", model=mid, n_frames=2),
            LadderVariant(variant_id=f"{tag}_shuf", backend="hf_vlm", model=mid, shuffle_frames=True),
            LadderVariant(variant_id=f"{tag}_lowres56", backend="hf_vlm", model=mid, resolution=56),
        ]
    v += [
        LadderVariant(variant_id="7b_rubric", backend="hf_vlm", model=Q7, prompt="rubric"),
        LadderVariant(variant_id="7b_f1", backend="hf_vlm", model=Q7, n_frames=1),
        LadderVariant(variant_id="7b_f4", backend="hf_vlm", model=Q7, n_frames=4),
        LadderVariant(variant_id="7b_f16", backend="hf_vlm", model=Q7, n_frames=16),
        LadderVariant(variant_id="7b_lowres112", backend="hf_vlm", model=Q7, resolution=112),
        # Heuristic floor (§4.3): if a frozen-encoder distance matches a 7B VLM,
        # that is a headline result on its own.
        LadderVariant(variant_id="dinov2_goal", backend="embedding", model="facebook/dinov2-base"),
        LadderVariant(variant_id="siglip_goal", backend="embedding",
                      model="google/siglip-base-patch16-224"),
    ]
    return v


def tolerance_ladder() -> list[LadderVariant]:
    """Rebuttal: the main VLM judges with the task's tolerance stated in cm.

    Each rung is an existing judge with its prompt swapped for the *_tol
    version, which adds one sentence (scoring.base.TOLERANCE_SENTENCE) and is
    otherwise verbatim. Only tasks with a measured tolerance are scored
    (src/nearmiss/data/task_tolerance.json).
    """
    return [
        LadderVariant(variant_id="q3vl8_binary_tol", backend="hf_vlm", model=Q3VL8,
                      prompt="binary_tol"),
        LadderVariant(variant_id="7b_binary_tol", backend="hf_vlm", model=Q7,
                      prompt="binary_tol"),
        LadderVariant(variant_id="7b_rubric_tol", backend="hf_vlm", model=Q7,
                      prompt="rubric_tol"),
        LadderVariant(variant_id="roboreward8b_ours_tol", backend="hf_vlm", model=RR8,
                      prompt="zero_shot_tol"),
    ]


GEMMA3 = "google/gemma-3-12b-it"  # Google; gated (license accepted on Hugging Face)


def gemma_ladder() -> list[LadderVariant]:
    """Rebuttal: an open-weight judge from a fifth base family (Google Gemma 3).

    Given the same three prompts the other non-Qwen judges were tried with, so
    the charitable best-per-model rule of the task decomposition applies to it
    unchanged.
    """
    return [LadderVariant(variant_id=f"gemma3_{tag}", backend="hf_vlm", model=GEMMA3,
                          prompt=prompt, notes="Gemma lineage")
            for tag, prompt in (("binary", "binary"), ("zs", "zero_shot"), ("rubric", "rubric"))]
