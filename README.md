# Vision-Language Reward Models Confuse Near-Misses with Successes in Robot Manipulation

Code, per-clip judge scores and analysis for the ICLR 2027 paper by Kevin Yang,
Kanpat Vesessook and Aaron Zhang.

VLM reward models are usually tested on failures that are easy to spot, and
then used on competent policies whose failures are small. This repository
builds failures at a known distance past each task's own success limit
(near-misses and gross failures), scores them with thirteen judges, and
measures how much worse the judges are on near-misses and what that costs when
a judge picks the best of several rollouts.

## Reproducing the paper without a GPU

Every number, table and figure in the paper is computed from the committed
score files under `results/`. No simulator, model weights or network access
are needed for this part.

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,plot]"
.venv/bin/python -m pytest -q          # ~1 min; includes byte-for-byte regeneration checks
cd paper && make                       # numbers.json -> main.pdf
```

| Paper artifact | Generator | Reads |
|---|---|---|
| `paper/numbers.json` (every in-text number) | `scripts/paper/paper_numbers.py` | `results/ladder*/`, `results/selection*/`, `results/resolution/resolution.json` |
| `paper/appendix_numbers.json`, `paper/tables/appendix_*.tex` | `scripts/paper/appendix_tables.py` | committed scores; records source SHA-256s |
| `paper/tables/resolution_main.tex`, `appendix_resolution*.tex` | `scripts/paper/resolution_tables.py` | `results/resolution/resolution.json` |
| Best-of-N, repair, construction, task-variance and task-scatter figures | `scripts/paper/paper_figures.py` | `results/`, writes `paper/figures/CAPTIONS.md` too |
| Near/gross AUROC figure (`h1_gap`) | `scripts/paper/h1_figure.py` | `results/ladder_10*_r2/`, `results/natural_arm_pooled.json` |
| Resolution curves | `scripts/analyze/resolution_curve.py --render-only` | `results/resolution/resolution.json` |
| Overview figure | `scripts/paper/overview_figure.py` or `render_overview_html.sh` | `paper/figures/frames/` |

The analysis JSONs those generators read are themselves produced from the raw
score files by the scripts in `scripts/analyze/` (for example
`selection_regime.py` writes `results/*/selection_regime.json`,
`repair_analysis.py` writes `results/repair_analysis.json`,
`core_judge_set.py` writes `results/core_judge_set.json`). All of them are CPU
only and re-runnable from the repository.

## Layout

```
src/nearmiss/          The library. numpy-only except for the scoring backends.
  config.py            Band multiples, functionality screen, judge pool, repair split
  ladder.py            LadderVariant and the swept judge ladders
  boundary.py          Per-instance predicate boundary search for scripted failures
  perturb.py           Scripted interventions
  metrics.py           AUROC, paired bootstrap, H2/H3 estimators
  resolution*.py       Resolution-curve estimators
  plotting.py          Shared judge colours/markers, rc params, guarded figure save
  envs/                LIBERO harness: replay a demo, apply a perturbation, verify
  scoring/             Scorer interface, prompts, readout-validity guard, SQLite cache
  data/                LeRobot episode loader (used by the readout diagnostic)

scripts/
  generate/            Build the trajectory pools (simulator + GPU for rendering)
  score/               Score pools with each judge (GPU) and the judge-repair training
  analyze/             CPU analyses over committed scores -> results/*.json
  paper/               Paper numbers, tables and figures from results/

slurm/                 SLURM launchers for generate/ and score/, one per job type
tests/                 Unit and regression tests, including the paper-artifact checks
results/               Per-clip scores and analysis outputs (CC BY 4.0, see results/LICENSE.md)
paper/                 LaTeX source, generated numbers, tables and figures
```

## Pipeline

1. **Generate** (`scripts/generate/generate_scripted.py`). For each LIBERO demo,
   replay it in MuJoCo, find the smallest terminal displacement that flips the
   task's success predicate by bisection (`nearmiss.boundary`), then render
   episodes at fixed multiples of that boundary: successes, displaced-but-still-
   successful controls, near-misses and gross failures. Every episode carries the
   simulator's verdict. `generate_metaworld.py` and `rollout_natural.py` build the
   Meta-World pool and the policy's own natural failures.
2. **Score** (`scripts/score/score_ladder_scripted.py`). Score every episode with
   every rung of the judge ladder (`nearmiss.ladder`): released robot reward
   models, general VLMs under several prompts, deliberately degraded variants and
   frozen-encoder goal-distance baselines. Scores are cached per (episode, rung).
   `train_judge_lora.py` / `score_tuned.py` are the judge-repair experiment;
   `score_api.py` scores the hosted API anchors.
3. **Analyze** (`scripts/analyze/`). Near-miss vs gross-failure AUROC per task
   and judge, the task-vs-judge variance decomposition, selection-regime and
   best-of-N retention, the displacement controls (H2), the resolution curves,
   and the repair transfer analysis.
4. **Paper** (`scripts/paper/`). See the table above.

## Running the GPU stages

The `slurm/` launchers assume a checkout at `~/scratch/nearmiss` with a venv
built by `slurm/setup_env.sh` (torch must be installed from the cu128 index
before the rest; the script does this). Set `HF_HOME` to a scratch location;
the ladder downloads about 60 GB of weights. Generation requests a GPU even
though physics is CPU-bound because `MUJOCO_GL=egl` needs one.

Two instrument checks are built in and worth knowing about. The VLM scorer
aborts on the first clip if the probability mass on the answer tokens is below
a floor, because a mis-positioned readout produces confident, textbook-shaped
curves from noise. And failures are sampled relative to each instance's own
predicate boundary rather than on an absolute distance grid, because a fixed
grid starves exactly the near-miss band the experiment exists to measure.

## Corrected labels, added tasks and the human study

The accepted paper adds analyses on all ten tasks of LIBERO-Spatial and
LIBERO-Object, twelve demonstrations per LIBERO-Goal task, and success labels
read on the last step of each rollout.

| What | Script | Output |
|---|---|---|
| Corrected labels and the headline numbers on them | `scripts/analyze/final_labels.py` | `results/final_labels_summary.json`, `results/relabeled/` |
| Checks on the construction and estimators (dense sweep, push directions and timings, step at the threshold, visibility, screen, estimators, fine-tuning seeds, policy pools) | `scripts/analyze/rebuttal_checks.py` | `results/rebuttal_checks.json`, `results/rebuttal_checks_agreed.json` |
| Variance shares, API judge counts, camera views, repeat calls, distance from the target | `scripts/analyze/rebuttal_extras.py` | `results/rebuttal_extras.json` |
| Human labelling study | `scripts/analyze/human_labels.py` | `results/human_labels/summary.json` |

The `agreed` label set under `results/relabeled/` is the one the paper reports.
Figures 3 and 4 and the appendix tables that predate these analyses use the
original task subsets and labels, as their captions say.

**Human study data.** `results/human_labels/` holds the study design, the clip
manifest and the summary the paper reports. The four raters' label files are in
`results/human_labels/raw/`, released with their agreement and identified by
code only. `labeling/` has the protocol and the rating page.

**Numbers without a script here.** Two values in the appendix were computed
during the review period by code that is not in this repository. They are the
share of rollouts whose replay reproduces the stored one (75%, 87% and 93%) and
the repeat-call agreement for Claude and GPT-5.5 (88 of 100 and 36 of 39).

## Licence and citation

Code is under the MIT licence (`LICENSE`). The scores, labels and analysis
outputs under `results/` are under CC BY 4.0 (`results/LICENSE.md`).

```bibtex
@inproceedings{yang2027nearmiss,
  title     = {Vision-Language Reward Models Confuse Near-Misses with Successes in Robot Manipulation},
  author    = {Yang, Kevin and Vesessook, Kanpat and Zhang, Aaron},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
