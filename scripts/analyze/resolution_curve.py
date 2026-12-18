#!/usr/bin/env python3
"""CPU-only resolution curves and exploratory displacement-collapse test.

Predictions and estimator choices are declared in nearmiss.resolution's module
docstring. Run tests/test_resolution.py before consuming real scores. Outputs,
including all report numbers, derive from results/resolution/resolution.json.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache' / 'matplotlib'))
import numpy as np
from nearmiss import resolution as estimator
from nearmiss.metrics import auroc
from nearmiss import resolution_loto as loto_estimator
from nearmiss import plotting
from nearmiss.config import (DEFAULT_JUDGES, FUNCTIONAL_MIN, GROSS_MIN_MULT, HELD_OUT,
                             NEAR_MAX_MULT, SUITES, TRAIN_TASKS, TRANSFER)

ENCODERS = ['dinov2_crop50', 'siglip_goal']
COLLAPSE_SUITES = ['libero_spatial', 'libero_object', 'metaworld']
PALETTE = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#000000', '#999933']
FAMILY_ORDER = ['VLM', 'frozen encoders', 'repair base', 'repair tuned']


def screen(rows):
    """Exactly h3.rung_metrics gross pooling, without its unrelated BoN draws."""
    rr, success = estimator.matched_rows(rows)
    failures = [r for r in rr if r['condition'] == 'F' and
                r.get('boundary_multiple', 0) >= GROSS_MIN_MULT]
    value = auroc([success[(r['task_id'], r['demo'])]['score'] for r in failures],
                  [r['score'] for r in failures]) if failures else None
    return value


def inputs():
    for suite, ladder, _ in SUITES + [('metaworld', 'results/ladder_metaworld', '')]:
        for judge in DEFAULT_JUDGES + ENCODERS:
            path = ROOT / ladder / f'scores_{judge}.json'
            if path.exists():
                yield suite, judge, 'frozen encoders' if judge in ENCODERS else 'VLM', path
    for path in sorted((ROOT / 'results/repair').glob('scores_*__*.json')):
        readout, suite = path.stem.removeprefix('scores_').split('__')
        if readout in ('base_binary', 'base_calibrated', 'tuned_binary', 'tuned_calibrated'):
            yield suite, f'repair_{readout}', 'repair ' + readout.split('_')[0], path


def repair_partition(rows, suite, training=False):
    """Use the canonical task split for both base and tuned readouts."""
    if suite == TRANSFER:
        return [] if training else rows
    tasks = TRAIN_TASKS[suite] if training else HELD_OUT[suite]
    return [r for r in rows if r['task_id'] in tasks]


def repair_control(rows, suite, judge, n_boot, seed):
    selected = [r for r in rows if r['condition'] in ('S', 'P_ok')]
    result = estimator.resolution(selected, n_boot, seed)
    return dict(suite=suite, judge=judge, cohort='in_sample_training_tasks',
                n_inst=result['n_inst'], task_ids=sorted({str(r['task_id']) for r in rows}),
                curves={'P_ok': result['curves']['P_ok']})


def make_cell(rows, record, n_boot, seed):
    result = estimator.resolution(rows, n_boot, seed)
    by_task = defaultdict(list)
    for r in rows:
        by_task[str(r['task_id'])].append(r)
    per_task = {task: dict(task_name=rr[0].get('task', task),
                          **estimator.resolution(rr, n_boot, seed))
                for task, rr in sorted(by_task.items())}
    return {**record, **result, 'per_task': per_task, 'collapse': {}}


def compute(n_boot, n_perm, seed):
    cells, excluded, inventory, controls = [], [], [], []
    repair_held, repair_train, placement = defaultdict(list), defaultdict(list), defaultdict(dict)
    repair_sources = defaultdict(list)
    for suite, judge, family, path in inputs():
        source_rows = json.loads(path.read_text())
        is_repair = family.startswith('repair ')
        rows = repair_partition(source_rows, suite) if is_repair else source_rows
        cohort = ('transfer' if suite == TRANSFER else 'held_out') if is_repair else 'original'
        if any(not np.isfinite(r['score']) for r in rows):
            raise ValueError(f'non-finite score: {path}')
        if is_repair and suite in HELD_OUT:
            train = repair_partition(source_rows, suite, training=True)
            repair_held[judge].extend(loto_estimator.namespaced(rows, suite))
            repair_train[judge].extend(loto_estimator.namespaced(train, suite))
            repair_sources[judge].append(str(path.relative_to(ROOT)))
            controls.append(repair_control(train, suite, judge, n_boot, seed))
        gross = screen(rows)
        record = dict(suite=suite, judge=judge, family=family, cohort=cohort,
                      task_ids=sorted({r['task_id'] for r in rows}),
                      source=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      n_rows=len(rows), n_source_rows=len(source_rows), gross_auroc=gross,
                      score_range=[min(r['score'] for r in rows), max(r['score'] for r in rows)],
                      passes_screen=gross is not None and gross >= FUNCTIONAL_MIN)
        record['grid'] = {condition: sorted({r['boundary_multiple'] for r in rows
                                            if r['condition'] == condition})
                          for condition in ('S', 'P_ok', 'F')}
        record['n_non_null_offsets'] = sum(r.get('target_offset_m') is not None for r in rows)
        inventory.append(record.copy())
        if suite in COLLAPSE_SUITES:
            placement[judge][suite] = loto_estimator.namespaced(rows, suite)
        if family == 'VLM' and not record['passes_screen']:
            excluded.append(record)
            continue
        print(f'{suite}: {judge} ({cohort})', flush=True)
        cells.append(make_cell(rows, record, n_boot, seed))
    for judge, rows in sorted(repair_held.items()):
        record = dict(suite='pooled_held_out', judge=judge, family='repair '+judge.split('_')[1],
                      cohort='held_out_primary', sources=repair_sources[judge], n_rows=len(rows),
                      task_ids=sorted({r['task_id'] for r in rows}), gross_auroc=screen(rows))
        record['passes_screen'] = record['gross_auroc'] is not None and record['gross_auroc'] >= FUNCTIONAL_MIN
        cells.append(make_cell(rows, record, n_boot, seed))
        controls.append(repair_control(repair_train[judge], 'pooled_training', judge, n_boot, seed))
    loto_results = {}
    for judge, suites in sorted(placement.items()):
        if len(suites) < 2:
            continue
        print(f'LOTO: {judge} ({", ".join(suites)})', flush=True)
        pooled = [r for rows in suites.values() for r in rows]
        def both(rr):
            return {name: loto_estimator.loto(rr, normalised=norm, n_boot=n_boot, n_perm=n_perm, seed=seed)
                    for name, norm in [('normalised', True), ('raw_sensitivity', False)]}
        loto_results[judge] = dict(suites=list(suites),
            cohort='held_out_and_transfer' if judge.startswith('repair_') else 'original',
            pooled=both(pooled), per_suite={suite: both(rr) for suite, rr in suites.items()})
    legacy = json.loads((ROOT / 'results/resolution/legacy_between_task_variance.json').read_text())
    return dict(metadata=dict(seed=seed, n_boot=n_boot, n_perm=n_perm,
                             thresholds=list(estimator.THRESHOLDS), min_instances=estimator.MIN_INST,
                             confidence_level=.95, control_multiple=.75,
                             functional_min=FUNCTIONAL_MIN, near_max_multiple=NEAR_MAX_MULT,
                             gross_min_multiple=GROSS_MIN_MULT, chance_auroc=.5, paper_threshold=.75,
                             paper_figure_width_in=5.5, paper_figure_height_in=5.8, paper_font_pt=7,
                             default_judges=DEFAULT_JUDGES, encoders=ENCODERS,
                             collapse_suites=COLLAPSE_SUITES,
                             held_out_tasks={k: sorted(v) for k,v in HELD_OUT.items()},
                             training_tasks={k: sorted(v) for k,v in TRAIN_TASKS.items()},
                             transfer_suite=TRANSFER, primary_repair_suite='pooled_held_out',
                             resolution_declaration=estimator.__doc__, loto_declaration=loto_estimator.__doc__),
                inventory=inventory, excluded=excluded, cells=cells, repair_in_sample=controls,
                loto=loto_results, legacy_between_task_variance=legacy)


def fmt(value, digits=3):
    return 'NR' if value is None else f'{value:.{digits}f}'


def scalar_text(r):
    if r['status'] == 'insufficient data':
        return 'insufficient'
    return f"{fmt(r['value'], 2)} [{fmt(r['ci'][0], 2)}, {fmt(r['ci'][1], 2)}]"


def control_point(cell, multiple):
    return next((p for p in cell['curves']['P_ok'] if p['x'] == multiple), None)


def control_text(cell, multiple):
    p = control_point(cell, multiple)
    if p is None:
        return 'unavailable'
    text = f"{fmt(p['auroc'])} [{fmt(p['ci'][0])}, {fmt(p['ci'][1])}]; n={p['n_inst']}"
    return text + ('; sparse' if not p['scalar_eligible'] else '')


def loto_table(entries):
    lines = ['| Judge / cohort | Tasks | MSE multiple | MSE cm | D [CI] | Permutation p | Valid boot / perm | Verdict |',
             '|---|---|---|---|---|---|---|---|']
    for label, r in entries:
        if r['difference'] is None:
            lines.append(f"| {label} | {r['n_tasks']} | — | — | — | — | — | inconclusive: {r['status']} |")
        else:
            lines.append(f"| {label} | {r['n_tasks']} | {fmt(r['mse_multiple'], 5)} | {fmt(r['mse_cm'], 5)} | "
                         f"{fmt(r['difference'], 5)} [{fmt(r['difference_ci'][0], 5)}, {fmt(r['difference_ci'][1], 5)}] | "
                         f"{fmt(r['permutation_p'])} | {r['n_boot_valid']} / {r['n_perm_valid']} | {r['verdict']} |")
    return lines


def report(data):
    m = data['metadata']
    primary = [(j, r['pooled']['normalised']) for j, r in data['loto'].items()]
    counts = {verdict: sum(r['verdict'] == verdict for _,r in primary)
              for verdict in ('holds', 'fails', 'inconclusive')}
    lines = ['# Corrected repair resolution and cross-suite LOTO collapse', '',
        'Generated from [resolution.json](../results/resolution/resolution.json) by `scripts/analyze/resolution_curve.py`. '
        'All table values come from that JSON. This analysis supersedes the previous pooled-training repair results and variance-collapse interpretation.', '',
        f"For normalised cross-suite LOTO, the displacement prediction holds for {counts['holds']} judges, "
        f"fails for {counts['fails']}, and is inconclusive for {counts['inconclusive']}. "
        'The table below reports each judge; these verdicts use instance-bootstrap intervals, conditional on the observed tasks.', '',
        '## Primary mechanism result: normalised LOTO', '',
        'D = MSE(multiple) − MSE(cm). Positive D favours the displacement prediction. '
        'The pooled rows combine available placement suites before leaving out tasks. '
        'Repair rows combine held-out Spatial tasks with Object transfer tasks only; they do not include training tasks.', '']
    lines += loto_table(primary)
    lines += ['', '## Re-declared prediction and estimator', '',
        'The revised declaration is in `src/nearmiss/resolution_loto.py`. '
        'It preceded revised real-data analysis; synthetic tests passed before that run. '
        'A displacement reader should predict unseen task curves better on centimetres. '
        'A tolerance-scaled reader should predict them better on boundary multiples. '
        'These are revised exploratory predictions, not a claim of preregistration.', '',
        'The primary test pools tasks across the requested placement suites. It includes each available judge with scores on multiple suites. '
        'The mechanism analysis selects by data availability, not by suite-level gross AUROC; the resolution figure applies the requested functionality screen.', '',
        f"Each task bin needs {m['min_instances']} distinct matched instances. "
        'Bins remain the observed multiple grid. The normalised score is (bin mean − task S mean) / (largest-multiple mean − task S mean). '
        'The fit requires the success anchor, the largest designed multiple, and an interior bin. '
        'Near-zero endpoint differences make normalisation undefined; exclusions and signed endpoint differences are in the JSON. '
        'Scores are not clipped after normalisation. '
        'Small endpoint differences can amplify noise into large losses and unstable ratio estimates. '
        'The JSON reports endpoint magnitudes and response extremes; the raw sensitivity retains the corresponding task set.', '',
        'Each LOTO fold fits weighted isotonic regression on the other tasks. Training tasks have equal total weight. '
        'Exact coordinate ties are combined before fitting. Normalised fits increase; raw-score sensitivity fits decrease. '
        'Both axes predict exactly the same held-out points, restricted to the intersection of their training supports. '
        'Interpolation never extrapolates. Errors average points within a task and then tasks equally. '
        'The JSON records evaluated multiples and coverage for every held-out task.', '',
        f"The analysis uses {m['n_boot']} instance-bootstrap replicates, {m['n_perm']} task permutations, and seed {m['seed']}. "
        f"Intervals have nominal {100*m['confidence_level']:.0f}% coverage. "
        'The bootstrap resamples whole instances within each task and recomputes coordinates, endpoint normalisation, fits, and shared evaluation masks. '
        'The original eligible task and bin set stays fixed. Failed normalisations or unsupported folds invalidate a replicate; valid counts are reported. '
        'Intervals are conditional on estimability and the observed task set, not uncertainty over new tasks.', '',
        'The null permutes complete task centimetre-coordinate profiles against fixed score-versus-multiple profiles. '
        'Both losses are recomputed on each permutation’s shared evaluation mask. '
        'The two-sided p-value measures distance from the null median. '
        'The null tests task-to-scale assignment; it does not establish a causal mechanism. '
        'Verdicts use the interval sign: wholly positive holds, wholly negative fails, otherwise inconclusive. '
        'Permutation p-values are separate, with no multiplicity correction.', '',
        '## Normalisation limits', '',
        'Endpoint normalisation uses the held-out task’s own success and largest-multiple scores. '
        'LOTO therefore tests shared curve shape given task calibration, not prediction without observing that task. '
        'The synthetic displacement positive control has a saturating response. A separate linear-displacement control shows a limit: '
        'normalising by each task’s endpoint can cancel its physical scale and favour multiples even for a pure displacement reader. '
        'Thus a failed normalised test is a failed collapse prediction under this definition, not proof of predicate reading.', '',
        'Absolute goal offsets can be nonzero for S and nonmonotonic across multiples. Fits sort on each selected axis. '
        'Binned mean offsets approximate within-task variation. Shared held-out points reduce support imbalance, but endpoint normalisation and finite training support remain constraints.', '',
        '## Raw-score sensitivity', '',
        'Raw rows use the same task eligibility and support rule, without baseline subtraction or endpoint division. '
        'Task-specific score baselines and score scales can dominate these errors; they are secondary.', '']
    lines += loto_table([(j,r['pooled']['raw_sensitivity']) for j,r in data['loto'].items()])
    lines += ['', '## Corrected repair split', '',
        'Both base and tuned cells use the same evaluation tasks from `repair_analysis.HELD_OUT`. '
        'Training-task membership comes from `train_judge_lora.TRAIN_TASKS`. Object is a transfer suite with no training tasks.', '',
        '| Suite | Held-out tasks | Training tasks |', '|---|---|---|']
    for suite, tasks in m['held_out_tasks'].items():
        lines.append(f"| {suite} | {', '.join(map(str,tasks))} | {', '.join(map(str,m['training_tasks'][suite]))} |")
    lines += ['', 'The primary repair estimand pools these held-out task sets across suites. '
              'Task IDs are namespaced by suite before pooling, so repeated demo or task IDs cannot merge instances. '
              'Per-suite cells remain available even when their failure bins are too sparse for a scalar.', '',
              f"The control column compares S with P_ok at the fixed {m['control_multiple']:.2f}× bin. "
              'It never substitutes a different bin for a sparse cell. High AUROC means the judge penalises valid perturbations.', '',
              '| Suite / cohort | Judge | Instances | ' + ' | '.join(f'r* at {t:.2f} [CI]' for t in m['thresholds']) +
              ' | S-vs-P_ok AUROC [CI]; control instances |', '|---|---|---|---|---|---|---|']
    for c in data['cells']:
        if c['family'].startswith('repair '):
            lines.append('| ' + ' | '.join([c['suite']+' / '+c['cohort'],c['judge'],str(c['n_inst'])]+
                [scalar_text(c['r_star'][f'{t:.2f}']) for t in m['thresholds']]+[control_text(c,m['control_multiple'])])+' |')
    lines += ['', '## Explicit in-sample valid-perturbation control', '',
              'These rows contain training tasks and answer a different question from held-out generalisation. '
              'The binary target labels P_ok as Yes; the calibrated target gives it partial credit below unperturbed success. '
              'A binary in-sample penalty despite a success label supports displacement sensitivity. '
              'A calibrated penalty alone can also follow its distinct training targets, so it is not a label contradiction.', '',
              '| Suite / cohort | Judge | S-vs-P_ok AUROC [CI]; control instances |', '|---|---|---|']
    for c in data['repair_in_sample']:
        lines.append(f"| {c['suite']} / in-sample training | {c['judge']} | {control_text(c,m['control_multiple'])} |")
    lines += ['', '## Resolution methods and all cells', '',
        'Resolution retains the original matched-success exclusion and calls `nearmiss.metrics.auroc`. '
        'Each comparison contributes its own S score to the pooled positive class; ties receive half credit. '
        'Whole-instance bootstraps share the resample across bins and both branches. '
        'Isotonic scalar fits weight eligible bins by comparison count and return the first observed crossing. '
        'NR means no crossing within measured support, including censored interval endpoints. '
        'Sparse bins remain in JSON and appear as hollow points; they do not set the scalar. '
        'Changing task composition across multiples can move a pooled crossing, so it is not a deployment guarantee.', '',
        f"VLM resolution cells require gross AUROC ≥ {m['functional_min']:.2f}; encoders and repair comparisons remain explicit exceptions. "
        'Verified F and P_ok labels take precedence over the nominal boundary, including unusual sub-boundary failures. '
        'The legacy paper-number keys are unchanged; only `_resolution` is replaced.', '',
        '| Suite / cohort | Judge | ' + ' | '.join(f'r* at {t:.2f} [CI]' for t in m['thresholds'])+' |',
        '|---|---|---|---|---|']
    for c in data['cells']:
        lines.append('| '+' | '.join([c['suite']+' / '+c['cohort'],c['judge']]+
                     [scalar_text(c['r_star'][f'{t:.2f}']) for t in m['thresholds']])+' |')
    lines += ['', '## Per-suite LOTO: secondary', '']
    lines += loto_table([(f'{j} / {suite} / {measure}',stat)
                        for j,r in data['loto'].items() for suite,measures in r['per_suite'].items()
                        for measure,stat in measures.items()])
    lines += ['', '## Superseded variance statistic', '',
        'The original between-task variance outputs remain under `legacy_between_task_variance` in resolution.json '
        'and in [the immutable archive](../results/resolution/legacy_between_task_variance.json). '
        'They are not evidence for the revised conclusion. Their repair rows contain training tasks. '
        'The earlier interpretation was limited by nearly proportional within-suite axes, unequal supports, and task-specific raw-score baselines.', '',
        '## Per-task scalars', '',
        'The JSON retains every task, including insufficient-data statuses. The following table lists estimable failure curves.', '',
        '| Suite | Judge | Task | ' + ' | '.join(f'r* at {t:.2f} [CI]' for t in m['thresholds'])+' |',
        '|---|---|---|---|---|---|']
    for c in data['cells']:
        for task,r in c['per_task'].items():
            if r['r_star']['0.75']['status'] != 'insufficient data':
                lines.append('| '+' | '.join([c['suite'],c['judge'],task]+
                             [scalar_text(r['r_star'][f'{t:.2f}']) for t in m['thresholds']])+' |')
    lines += ['', '## Paper figure', '',
              '![Paper resolution figure](../results/resolution/resolution_curves_paper.png)', '',
              '[Draft caption and JSON-key trace](../results/resolution/CAPTION.md). '
              'The repair panel uses pooled held-out binary scores only. '
              'The older collapse_test figures are archival views of the superseded variance analysis.', '']
    return '\n'.join(lines)


def caption(data):
    m=data['metadata']
    base=next(c for c in data['cells'] if c['suite']=='pooled_held_out' and c['judge']=='repair_base_binary')
    tuned=next(c for c in data['cells'] if c['suite']=='pooled_held_out' and c['judge']=='repair_tuned_binary')
    trace=lambda c: f"cells[suite={c['suite']},judge={c['judge']}]"
    return '\n'.join(['# Draft paper caption', '',
        '**Judge resolution across task suites and held-out repair tasks.** '
        'Solid lines show S-vs-F AUROC; dashed lines show S-vs-P_ok AUROC. '
        'The horizontal axis gives displacement in units of each instance’s predicate boundary. '
        f"Shading marks the near band (≤{m['near_max_multiple']:.2f}×) and gross band (≥{m['gross_min_multiple']:.2f}×). "
        f"Horizontal reference lines mark chance ({m['chance_auroc']:.2f}) and the resolution threshold ({m['paper_threshold']:.2f}). "
        f"VLM cells pass the suite-level gross-AUROC screen (≥{m['functional_min']:.2f}); the frozen encoders are retained as controls. "
        f"Lines connect bins with at least {m['min_instances']} matched instances; hollow points mark sparser bins. "
        f"Ribbons show pointwise {100*m['confidence_level']:.0f}% instance-bootstrap intervals. "
        'The repair panel compares base and tuned binary readouts on pooled held-out tasks only; the Object transfer suite is excluded from that pool. '
        f"At the plotted threshold, pooled held-out r* is {scalar_text(base['r_star'][f'{m['paper_threshold']:.2f}'])} for base "
        f"and {scalar_text(tuned['r_star'][f'{m['paper_threshold']:.2f}'])} for tuned. "
        'The displayed branches are raw AUROC; r* uses an isotonic fit to the eligible failure bins. '
        'NR denotes a threshold not reached within measured support. '
        'A low failure-resolution scalar does not establish predicate specificity when the P_ok branch is also above chance.', '',
        '## Numeric trace to resolution.json', '',
        '| Caption quantity | JSON key |', '|---|---|',
        '| Near / gross limits | `metadata.near_max_multiple`, `metadata.gross_min_multiple` |',
        '| Chance / resolution reference lines | `metadata.chance_auroc`, `metadata.paper_threshold` |',
        '| Functionality cutoff | `metadata.functional_min` |',
        '| Minimum matched instances | `metadata.min_instances` |',
        '| Confidence level | `metadata.confidence_level` |',
        f"| Base r* and interval | `{trace(base)}.r_star[\"{m['paper_threshold']:.2f}\"]` |",
        f"| Tuned r* and interval | `{trace(tuned)}.r_star[\"{m['paper_threshold']:.2f}\"]` |",
        '| Every curve point / ribbon | `cells[suite,judge].curves.F[]`, `cells[suite,judge].curves.P_ok[]`: `x`, `auroc`, `ci`, `n_inst` |',
        '| Held-out membership | `metadata.held_out_tasks`; pooled cell `task_ids` |', ''])


PAPER_PANELS=[('libero_spatial','LIBERO Spatial'),('libero_object','LIBERO Object'),
              ('libero_goal','LIBERO Goal'),('libero_10','LIBERO 10'),
              ('metaworld','Meta-World'),('pooled_held_out','Held-out repair (binary)')]
MAIN_PANELS=[('libero_spatial','LIBERO-Spatial'),('libero_10','LIBERO-Long'),
             ('pooled_held_out','Fine-tuned, held-out tasks')]


def judge_labels():
    """One naming scheme for figures and tables: scripts/paper/paper_numbers.py::JUDGES."""
    from paper_numbers import JUDGES
    labels=dict(JUDGES)
    labels.update({'pixtral_rubric':'Pixtral-12B (rubric)','smolvlm2_graded':'SmolVLM2 (graded)',
                   'repair_base_binary':'Qwen2.5-VL-7B base','repair_tuned_binary':'Qwen2.5-VL-7B LoRA-tuned'})
    return labels


def paper_figure(data, out):
    """Six-panel appendix figure (2 x 3) with the still-successful branch."""
    _panel_figure(data, out/'resolution_curves_paper', PAPER_PANELS, (2,3),
                  (data['metadata']['paper_figure_width_in'], 5.0), dashed=True)


def main_figure(data, out):
    """Main-text figure (one row of three): a single-stage suite, the long-horizon suite, the held-out repair."""
    _panel_figure(data, out/'resolution_curves_main', MAIN_PANELS, (1,3),
                  (data['metadata']['paper_figure_width_in'], 1.9), dashed=False, exclude=MAIN_EXCLUDE,
                  side_legend=True)


# The main text reports only the judges of Figure 3; the rubric variants stay in the appendix figure.
MAIN_EXCLUDE={'7b_rubric','pixtral_rubric'}


def _panel_figure(data, path, panels, shape, figsize, dashed, exclude=frozenset(), side_legend=False):
    """Small multiples with one shared legend below. Nothing is written inside the panels:
    the bands, reference lines and hollow points are explained once, in the caption."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    m=data['metadata']; near,gross,thr=m['near_max_multiple'],m['gross_min_multiple'],m['paper_threshold']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size': 7, 'axes.titlesize': 8, 'axes.labelsize': 7,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                         'pdf.fonttype': 42, 'savefig.dpi': 220, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.linewidth': .5})
    selected={suite:[c for c in data['cells'] if c['suite']==suite and c['judge'] not in exclude and
                    ((c['judge'] in ('repair_base_binary','repair_tuned_binary')) if suite=='pooled_held_out' else
                     (not c['family'].startswith('repair ') and (c['passes_screen'] or c['judge'] in ENCODERS)))]
              for suite,_ in panels}
    shown={c['judge'] for cc in selected.values() for c in cc}
    # Hue is the base model and shade the variant, as in every other judge figure.
    colour={j:plotting.colour(j) for j in shown}
    marker={j:plotting.marker(j) for j in shown}
    xmax=4.1
    rows,cols=shape
    legend_rows=1+max(sum(k in shown for k,_,_ in members) for _,_,members in plotting.FAMILIES)
    bottom=(.42+(0 if side_legend else .125*legend_rows)+(.17 if dashed else 0))/figsize[1]
    fig,axes=plt.subplots(*shape,figsize=figsize,sharey=True,sharex=True,squeeze=False)
    fig.subplots_adjust(left=.085,right=.80 if side_legend else .99,top=1-.25/figsize[1],bottom=bottom,
                        wspace=.08,hspace=.28)
    ylo=.3 if side_legend else 0
    for ax,(suite,title) in zip(axes.flat,panels):
        ax.axvspan(0,near,color='#56B4E9',alpha=.10,lw=0)
        ax.axvspan(gross,xmax,color='#E69F00',alpha=.10,lw=0)
        ax.axhline(m['chance_auroc'],color='.55',lw=.6,ls=':')
        ax.axhline(thr,color='.35',lw=.6,ls='-.')
        for c in selected[suite]:
            j=c['judge']; col=colour[j]
            for branch,ls in [('F','-')]+([('P_ok','--')] if dashed else []):
                pts=c['curves'][branch]
                live=[p for p in pts if p['scalar_eligible']]
                sparse=[p for p in pts if not p['scalar_eligible']]
                ax.plot([p['x'] for p in live],[p['auroc'] for p in live],color=col,marker=marker[j],ls=ls,
                        lw=.9,ms=2.2,zorder=3)
                if branch=='F':
                    ax.fill_between([p['x'] for p in live],[p['ci'][0] for p in live],[p['ci'][1] for p in live],
                                    color=col,alpha=.05,lw=0)
                ax.scatter([p['x'] for p in sparse],[p['auroc'] for p in sparse],s=6,facecolors='none',
                           edgecolors=col,linewidths=.4,alpha=.45)
        ax.set_title(title)
        ax.set_xlim(0,xmax); ax.set_ylim(ylo,1.03)
        ax.set_xticks([0,1,2.5,4],['0','1','2.5','4'])
        yt=[t for t in (0,.5,.75,1) if t>=ylo]
        ax.set_yticks(yt,[('0' if t==0 else f'{t:g}'.lstrip('0')) for t in yt])
        ax.tick_params(length=2,width=.5)
    for ax in axes[:,0]: ax.set_ylabel('AUROC')
    for ax in axes[-1,:]: ax.set_xlabel('Boundary multiple')
    for ax in list(axes.flat)[len(panels):]: ax.set_visible(False)
    key_h=.17 if dashed else 0  # inches for the line-style row under the judge legend
    if side_legend:
        plotting.grouped_legend(fig,shown,line=True,stacked=True,loc='center left',
                                   bbox_to_anchor=(.81,.5),handlelength=1.4,borderaxespad=0,
                                   labelspacing=.12)
    else:
        plotting.grouped_legend(fig,shown,line=True,loc='lower center',bbox_to_anchor=(.5,key_h/figsize[1]),
                                   columnspacing=1.2,handlelength=1.4)
    if dashed:
        fig.legend(handles=[Line2D([],[],color='.35',lw=1,label='success vs failure'),
                            Line2D([],[],color='.35',lw=1,ls='--',label='success vs still-successful perturbation')],
                   loc='lower center',ncol=2,frameon=False,columnspacing=2,handlelength=2.4,bbox_to_anchor=(.5,-.01))
    fig.canvas.draw()
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text():
            assert t.get_fontsize()>=7,t.get_text()
            b=t.get_window_extent(fig.canvas.get_renderer())
            if b.x0<-1 or b.y0<-1 or b.x1>fig.bbox.width+1 or b.y1>fig.bbox.height+1:
                raise ValueError(f'Text outside canvas: {t.get_text()}')
    save(fig,path)


def overview_figure(data, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.size': 7, 'axes.titlesize': 8, 'axes.labelsize': 7,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                         'pdf.fonttype': 42, 'savefig.dpi': 180})
    suites = list(dict.fromkeys(c['suite'] for c in data['cells']))
    judges = list(dict.fromkeys(c['judge'] for c in data['cells']))
    fig, axes = plt.subplots((len(suites)+1)//2, 2, figsize=(5.5, 10), squeeze=False, sharex=True, sharey=True)
    for ax, suite in zip(axes.flat, suites):
        ax.axvspan(0, NEAR_MAX_MULT, color='#56B4E9', alpha=.10)
        ax.axvspan(GROSS_MIN_MULT, 4.05, color='#E69F00', alpha=.10)
        ax.axhline(.5, color='.5', lw=.6, ls=':')
        ax.axvline(1, color='.6', lw=.6)
        for c in data['cells']:
            if c['suite'] != suite:
                continue
            i = judges.index(c['judge'])
            color, marker = PALETTE[i % len(PALETTE)], ['o', 's'][i//len(PALETTE)]
            for branch, ls in [('F', '-'), ('P_ok', '--')]:
                all_points = c['curves'][branch]
                p = [v for v in all_points if v['scalar_eligible']]
                sparse = [v for v in all_points if not v['scalar_eligible']]
                ax.scatter([v['x'] for v in sparse], [v['auroc'] for v in sparse],
                           facecolors='none', edgecolors=color, s=7, linewidths=.5, alpha=.45)
                ax.plot([v['x'] for v in p], [v['auroc'] for v in p], ls=ls,
                        color=color, marker=marker, ms=2, lw=.8)
                ax.fill_between([v['x'] for v in p], [v['ci'][0] for v in p], [v['ci'][1] for v in p],
                                color=color, alpha=.045, linewidth=0)
        ax.set_title(suite)
        ax.set_xlim(0, 4.05); ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 1, 2.5, 4]); ax.set_xlabel('Predicate-boundary multiple')
        ax.set_ylabel('S-vs-comparison AUROC')
    for ax in list(axes.flat)[len(suites):]:
        ax.set_visible(False)
    handles = [Line2D([], [], color=PALETTE[i % len(PALETTE)], marker=['o', 's'][i//len(PALETTE)],
                      ms=3, lw=1, label=j) for i, j in enumerate(judges)]
    handles += [Line2D([], [], color='.4', ls='-', label='S vs F'),
                Line2D([], [], color='.4', ls='--', label='S vs P_ok')]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0, .18, 1, 1))
    save(fig, out / 'resolution_curves')

def save(fig, path):
    import matplotlib.pyplot as plt
    fig.savefig(path.with_suffix('.pdf'), metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(path.with_suffix('.png'))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n-boot', type=int, default=1000)
    parser.add_argument('--n-perm', type=int, default=999)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--render-only', action='store_true', help='Regenerate report and figures from committed JSON')
    parser.add_argument('--fig-out', type=Path, default=None, help='Write figures here instead of results/resolution')
    args = parser.parse_args()
    out = ROOT / 'results/resolution'
    out.mkdir(parents=True, exist_ok=True)
    if not args.render_only:
        data = compute(args.n_boot, args.n_perm, args.seed)
        (out / 'resolution.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    data = json.loads((out / 'resolution.json').read_text())
    (ROOT / 'docs').mkdir(exist_ok=True)
    (ROOT / 'docs/resolution-metric.md').write_text(report(data))
    fig_out = args.fig_out or out
    fig_out.mkdir(parents=True, exist_ok=True)
    overview_figure(data, fig_out)
    paper_figure(data, fig_out)
    main_figure(data, fig_out)
    (out / 'CAPTION.md').write_text(caption(data))
    print(f"Wrote {len(data['cells'])} cells to {out.relative_to(ROOT)}", flush=True)


if __name__ == '__main__':
    main()
