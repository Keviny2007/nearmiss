# Draft paper caption

**Judge resolution across task suites and held-out repair tasks.** Solid lines show S-vs-F AUROC; dashed lines show S-vs-P_ok AUROC. The horizontal axis gives displacement in units of each instance’s predicate boundary. Shading marks the near band (≤1.35×) and gross band (≥2.50×). Horizontal reference lines mark chance (0.50) and the resolution threshold (0.75). VLM cells pass the suite-level gross-AUROC screen (≥0.55); the frozen encoders are retained as controls. Lines connect bins with at least 8 matched instances; hollow points mark sparser bins. Ribbons show pointwise 95% instance-bootstrap intervals. The repair panel compares base and tuned binary readouts on pooled held-out tasks only; the Object transfer suite is excluded from that pool. At the plotted threshold, pooled held-out r* is 4.00 [1.70, NR] for base and 1.35 [0.50, 2.50] for tuned. The displayed branches are raw AUROC; r* uses an isotonic fit to the eligible failure bins. NR denotes a threshold not reached within measured support. A low failure-resolution scalar does not establish predicate specificity when the P_ok branch is also above chance.

## Numeric trace to resolution.json

| Caption quantity | JSON key |
|---|---|
| Near / gross limits | `metadata.near_max_multiple`, `metadata.gross_min_multiple` |
| Chance / resolution reference lines | `metadata.chance_auroc`, `metadata.paper_threshold` |
| Functionality cutoff | `metadata.functional_min` |
| Minimum matched instances | `metadata.min_instances` |
| Confidence level | `metadata.confidence_level` |
| Base r* and interval | `cells[suite=pooled_held_out,judge=repair_base_binary].r_star["0.75"]` |
| Tuned r* and interval | `cells[suite=pooled_held_out,judge=repair_tuned_binary].r_star["0.75"]` |
| Every curve point / ribbon | `cells[suite,judge].curves.F[]`, `cells[suite,judge].curves.P_ok[]`: `x`, `auroc`, `ci`, `n_inst` |
| Held-out membership | `metadata.held_out_tasks`; pooled cell `task_ids` |
