"""The downstream link, H3 (§4.5).

Best-of-N action-chunk reranking: sample N chunks from the policy, score each
with the reward model, execute the argmax. Measure success-rate gain per ladder
variant, then regress that gain on near-miss AUROC and on overall ranking
accuracy *separately*. No training required.

This is the highest-value item in the proposal per unit compute. Prioritize it
over a third environment, over the real-robot arm, and over anything else that
competes for the last two weeks.

On the BoN-vs-RL objection: a reviewer will say best-of-N is not RL, since
under BoN the policy distribution is fixed while under RL the policy moves and
actively seeks out reward-model errors. The answer is that BoN is the
*conservative* case — if the signal is already uninformative without adversarial
pressure from a moving policy, RL is strictly worse. That argument goes in the
paper's §4.5, not in the rebuttal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import DissociationResult, double_dissociation


@dataclass
class BoNResult:
    variant_id: str
    n_candidates: int
    success_rate: float
    baseline_success_rate: float

    @property
    def gain(self) -> float:
        return self.success_rate - self.baseline_success_rate


def best_of_n_rollout(policy, env, scorer, task: str, n_candidates: int = 8, seed: int = 0):
    """One BoN episode. STUB — week 5.

    Baseline is n_candidates=1 with the same seeds, so the gain is measured
    against the same policy rather than against a separately-run control.
    """
    raise NotImplementedError(
        "Week 5. Sample n_candidates action chunks per decision point, score each with "
        "`scorer`, execute the argmax, and return the verified outcome."
    )


def h3_analysis(results: list[BoNResult], near_miss_auroc: dict[str, float], overall_acc: dict[str, float]) -> DissociationResult:
    """The money plot's underlying numbers (§4.5).

    Two scatters: gain vs near-miss AUROC should have a slope, gain vs overall
    ranking accuracy should be flat. The claim lives entirely in the contrast —
    ρ=0.8 against ρ=0.6 is not a finding, it is a footnote saying one metric is
    slightly better.
    """
    ids = [r.variant_id for r in results]
    return double_dissociation(
        downstream_gain=np.array([r.gain for r in results]),
        near_miss_auroc=np.array([near_miss_auroc[i] for i in ids]),
        overall_accuracy=np.array([overall_acc[i] for i in ids]),
    )
