"""Constants shared across the analysis scripts.

Every value here was previously defined in two or more scripts. Collecting them
guarantees that the near/gross band definition, the functionality screen, the
judge pool and the repair split are literally the same objects everywhere they
are used, so a change in one place cannot leave another analysis on the old
value.
"""

from __future__ import annotations

# --- Bands ------------------------------------------------------------------
# Bands are defined as multiples of each instance's *own* predicate boundary,
# not as absolute distances. LIBERO's bowl-on-plate predicate tolerates roughly
# five centimetres and the exact tolerance varies per instance, so an absolute
# "near = under 6 cm" rule both starves the near band and mixes instances whose
# boundaries differ. A near-miss is the smallest placement error that actually
# fails; a gross failure is several times that. Both multiples are
# preregistered.
NEAR_MAX_MULT = 1.35
GROSS_MIN_MULT = 2.5

# Overall (success vs all failures) AUROC below which a judge is not doing the
# task at all. Such a judge contributes variance that answers "does this model
# work?" rather than "how good is this model", and the two questions should not
# be pooled: the first has an obvious answer and would dominate the second.
FUNCTIONAL_MIN = 0.55

# --- Suites -----------------------------------------------------------------
DEFAULT_SUITES = [
    ("libero_spatial", "results/ladder"),
    ("libero_object", "results/ladder_object"),
    ("libero_goal", "results/ladder_libero_goal"),
    ("libero_10", "results/ladder_libero_10"),
    ("libero_10_trunc", "results/ladder_libero_10_trunc"),
]
# The same suites with the directory that holds each one's selection-regime
# output.
SUITES = [
    ("libero_spatial", "results/ladder", "results/selection"),
    ("libero_object", "results/ladder_object", "results/selection_object"),
    ("libero_goal", "results/ladder_libero_goal", "results/sel_ladder_libero_goal"),
    ("libero_10", "results/ladder_libero_10", "results/sel_ladder_libero_10"),
    ("libero_10_trunc", "results/ladder_libero_10_trunc",
     "results/sel_ladder_libero_10_trunc"),
]

# --- Judges -----------------------------------------------------------------
# Judge pool for the task-vs-judge decomposition. The last two are deliberately
# from other base families: an all-Qwen pool restricts the range on the very
# axis the decomposition makes a claim about, and would understate judge
# variance. Pixtral is Mistral-based, SmolVLM2 is Llama-based.
# Each judge appears once, under the best prompt found for it. Fixing one prompt
# across families would measure prompt fit as much as capability: Pixtral spans
# 0.276 to 0.663 overall on prompt alone, a wider range than the entire
# judge-to-judge spread. Best-per-model is the charitable reading for each and
# is how they would actually be deployed; it is stated rather than silent.
DEFAULT_JUDGES = ["roboreward8b", "roboreward8b_ours", "topreward_q3vl8",
                  "q3vl8_binary", "7b_binary", "7b_rubric",
                  "pixtral_rubric", "smolvlm2_graded"]
QWEN_ONLY = DEFAULT_JUDGES[:6]
NON_QWEN = DEFAULT_JUDGES[6:]

# Judges reported in the main-text tables, with their display labels.
JUDGES = [
    ("roboreward8b", "RoboReward-8B (as released)"),
    ("roboreward8b_ours", "RoboReward-8B (our prompt)"),
    ("topreward_q3vl8", "TOPReward / Qwen3-VL-8B"),
    ("q3vl8_binary", "Qwen3-VL-8B"),
    ("7b_binary", "Qwen2.5-VL-7B"),
    ("7b_rubric", "Qwen2.5-VL-7B (rubric)"),
    ("dinov2_crop50", "DINOv2 goal-distance"),
    ("siglip_goal", "SigLIP goal-distance"),
]

# --- Repair split -----------------------------------------------------------
# The judge-repair experiment splits at the task level. Tasks not listed in
# either set are excluded from that suite; TRANSFER is scored only, never
# trained on.
TRAIN_TASKS = {
    "libero_spatial": {0, 2},
    "libero_goal": {0, 2, 3, 5, 6, 8, 9},
    "libero_10_r2": {0, 2, 3, 5, 6, 8, 9},
}
HELD_OUT = {
    "libero_spatial": {4},
    "libero_goal": {1, 4, 7},
    "libero_10_r2": {1, 4, 7},
}
TRANSFER = "libero_object"

# Rebuttal, post hoc: the same design with a second choice of transfer suite.
# Goal is held out entirely and Object takes over Goal's train/held-out task
# split, which needs Object's tasks 5-9 (generated for the rebuttal, hence the
# extra data directory). "submission" is the preregistered split above.
REPAIR_SPLITS = {
    "submission": {"train": TRAIN_TASKS, "held_out": HELD_OUT, "transfer": TRANSFER,
                   "extra_dirs": {}},
    "goal_transfer": {
        "train": {"libero_spatial": {0, 2}, "libero_object": {0, 2, 3, 5, 6, 8, 9},
                  "libero_10_r2": {0, 2, 3, 5, 6, 8, 9}},
        "held_out": {"libero_spatial": {4}, "libero_object": {1, 4, 7},
                     "libero_10_r2": {1, 4, 7}},
        "transfer": "libero_goal",
        "extra_dirs": {"libero_object": ["libero_object_ext"]},
    },
}
