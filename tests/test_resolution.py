"""Known answers must pass before resolution_curve.py reads real scores."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from nearmiss.resolution import (bin_curve, collapse, crossing, dispersion, interval,
                                resolution, resample, clusters)


def synthetic(reader, n=48):
    rng = np.random.default_rng(17)
    rows = []
    for task, tolerance in enumerate(np.linspace(.015, .045, 6)):
        for demo in range(n):
            for mult in [0, .25, .5, .75, 1., 1.2, 1.35, 1.75, 2.5, 3., 4.]:
                displacement = mult * tolerance
                # Smooth, non-saturated response; both axes share substantial support.
                drop = displacement * 4 if reader == 'displacement' else max(mult-1, 0) * .10
                score = np.clip(.8-drop+rng.normal(0, .10), 0, 1)
                rows.append(dict(task_id=task, task=str(task), demo=demo,
                                 condition='S' if mult == 0 else 'P_ok' if mult <= 1 else 'F',
                                 boundary_multiple=mult, target_offset_m=displacement, score=score))
    return rows


@pytest.mark.parametrize('reader,sign', [('displacement', 1), ('predicate', -1)])
@pytest.mark.parametrize('measure', ['mean_score', 'auroc'])
def test_collapse_recovers_mechanism(reader, sign, measure):
    result = collapse(synthetic(reader), measure, n_boot=30, n_perm=49)
    assert sign * result['difference'] > 0
    assert all(sign * v > 0 for v in result['difference_ci'])
    assert result['n_boot_valid'] == 30
    assert result['n_perm_valid'] == 49
    assert 0 < result['permutation_p'] <= 1


def test_planted_resolution_threshold_and_censoring():
    # S=.5; a known fraction of F scores are .25 and the rest .75.
    rows = []
    for demo in range(100):
        rows.append(dict(task_id=0, demo=demo, condition='S', score=.5, boundary_multiple=0))
        for mult, fraction in [(1., .5), (1.35, .6), (2., .75), (3., .85)]:
            rows.append(dict(task_id=0, demo=demo, condition='F', boundary_multiple=mult,
                             score=.25 if demo < 100*fraction else .75))
    result = resolution(rows, n_boot=40)
    assert [result['r_star'][t]['value'] for t in ['0.70', '0.75', '0.80']] == [2., 2., 3.]
    assert crossing([1, 2, 3], [.8, .6, .9], [1, 1, 1], .75) == 3
    assert crossing([1, 2], [.5, .6], [1, 1], .75) is None
    assert interval([2.] * 90 + [None] * 10, censored=True) == [2., None]
    assert interval([None] * 10, censored=True) == [None, None]


def test_uses_existing_pooled_auroc_and_excludes_orphans():
    from nearmiss.metrics import auroc
    rows = [dict(task_id=0, demo=0, condition='S', score=.6),
            dict(task_id=0, demo=1, condition='S', score=.9),
            dict(task_id=0, demo=0, condition='F', score=.5, boundary_multiple=1),
            dict(task_id=0, demo=1, condition='F', score=.8, boundary_multiple=1),
            dict(task_id=0, demo=9, condition='F', score=0., boundary_multiple=1)]
    assert bin_curve(rows, 'F')[0]['auroc'] == auroc([.6, .9], [.5, .8]) == .75
    for r in rows:
        r['score'] = .5
    assert bin_curve(rows, 'F')[0]['auroc'] == .5


def test_bootstrap_keeps_whole_instances_and_both_branches():
    rows = synthetic('predicate', n=8)
    sampled = resample(clusters(rows), np.random.default_rng(0))
    assert all(len(group) == 11 for group in clusters(sampled))
    assert all({r['condition'] for r in group} == {'S', 'P_ok', 'F'}
               for group in clusters(sampled))
    a = resolution(rows[:88], n_boot=8)
    b = resolution(rows[:88], n_boot=8)
    assert a == b
    assert len(a['curves']['P_ok']) == 4
    assert resolution(rows[:11], n_boot=3, min_inst=8)['r_star']['0.75']['status'] == 'insufficient data'


def test_no_extrapolation_or_degenerate_support():
    curves = {str(i): dict(multiple=[i, i+1], cm=[i, i+1], y=[0, 1]) for i in range(3)}
    assert dispersion(curves, 'cm') == (None, None)


def test_physical_axis_sorts_nonmonotonic_offsets_and_retains_success_offset():
    from nearmiss.resolution import axis_points, task_curves
    c = dict(multiple=[0, 1, 2], cm=[2, 1, 3], y=[.8, .9, .7])
    x, y = axis_points(c, 'cm')
    assert x.tolist() == [1, 2, 3]
    assert y.tolist() == [.9, .8, .7]
    assert dispersion({str(i): c for i in range(3)}, 'cm')[0] == pytest.approx(0)
    c['cm'] = [1, 1, 2]
    assert axis_points(c, 'cm')[1].tolist() == pytest.approx([.85, .7])
    rows = synthetic('displacement', n=8)
    for r in rows:
        if r['condition'] == 'S':
            r['target_offset_m'] = .02
    assert len(task_curves(rows, 'mean_score')) == 6


def test_equal_scale_permutation_null_and_axis_unit_invariance():
    rows = synthetic('predicate', n=8)
    for r in rows:
        r['target_offset_m'] = r['boundary_multiple'] * .02
    result = collapse(rows, 'mean_score', n_boot=5, n_perm=19)
    assert result['difference'] == pytest.approx(0, abs=1e-15)
    assert result['permutation_p'] == 1
    from nearmiss.resolution import task_curves
    curves = task_curves(rows, 'mean_score')
    scaled = {k: {**c, 'cm': [x*100 for x in c['cm']]} for k, c in curves.items()}
    assert dispersion(curves, 'cm')[0] == pytest.approx(dispersion(scaled, 'cm')[0])


def test_gross_screen_reuses_h3_pooling():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from h3_experiment import rung_metrics
    from resolution_curve import screen
    rows = synthetic('displacement', n=8)
    for r in rows:
        r['success'] = r['condition'] != 'F'
    assert screen(rows) == rung_metrics(rows)['gross_auroc']


def synthetic_loto(reader, n=40):
    rng = np.random.default_rng(23)
    rows = []
    for task, boundary in enumerate([.04, .07, .09]):
        for demo in range(n):
            for mult in [0, .25, .5, .75, 1, 1.15, 1.35, 1.7, 2.5, 4]:
                d = mult*boundary
                drop = 1-np.exp(-d/.04) if reader == 'displacement' else 1-np.exp(-max(mult-1, 0))
                rows.append(dict(task_id=task, demo=demo, condition='S' if not mult else
                                 'P_ok' if mult < 1 else 'F', boundary_multiple=mult,
                                 target_offset_m=d, score=.85-.7*drop+rng.normal(0, .003)))
    return rows


@pytest.mark.parametrize('reader,sign', [('displacement', 1), ('predicate', -1)])
def test_loto_recovers_axis_on_four_seven_nine_cm_boundaries(reader, sign):
    from nearmiss.resolution_loto import loto
    r = loto(synthetic_loto(reader), n_boot=25, n_perm=29)
    assert sign*r['difference'] > 0
    assert all(sign*v > 0 for v in r['difference_ci'])
    assert r['n_boot_valid'] == 25
    assert r['n_perm_valid'] == 29
    assert r['verdict'] == ('holds' if sign > 0 else 'fails')


def test_loto_normalisation_and_shared_evaluation_support():
    from nearmiss.resolution import task_curves
    from nearmiss.resolution_loto import prepare, loto_errors
    raw = task_curves(synthetic_loto('displacement'), 'mean_score')
    curves, excluded = prepare(raw)
    assert not excluded
    assert all(c['y'][0] == 0 and c['y'][-1] == 1 for c in curves.values())
    shifted = {k: {**c, 'y': [float(k)+2*y for y in c['y']]} for k,c in raw.items()}
    shifted, _ = prepare(shifted)
    assert loto_errors(shifted)['difference'] == pytest.approx(loto_errors(curves)['difference'])
    result = loto_errors(curves)
    # Largest physical endpoint of held-out 9 cm task lies beyond train support;
    # it must be removed from BOTH losses rather than favouring multiples.
    assert 4 not in result['folds']['2']['evaluated_multiples']
    assert result['folds']['2']['n_points'] < result['folds']['2']['n_available']


def test_loto_constant_endpoints_excluded_and_linear_displacement_limit():
    from nearmiss.resolution_loto import prepare, loto_errors, namespaced
    raw = {str(i): dict(multiple=[0,.5,1,2,4],cm=[b*x for x in [0,.5,1,2,4]],
                       y=[.8-.01*b*x for x in [0,.5,1,2,4]]) for i,b in enumerate([4,7,9])}
    curves, _ = prepare(raw)
    # Endpoint normalisation cancels the linear physical scale: known limitation.
    assert loto_errors(curves)['difference'] < 0
    raw['0']['y'] = [1]*5
    curves, excluded = prepare(raw)
    assert '0' in excluded and loto_errors(curves) is None
    rr = [dict(task_id=1, demo=0, condition='S',score=1)]
    assert namespaced(rr, 'a')[0]['task_id'] != namespaced(rr, 'b')[0]['task_id']


def test_repair_split_and_pooled_instance_keys():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from resolution_curve import repair_partition, HELD_OUT, TRAIN_TASKS
    from nearmiss.resolution_loto import namespaced
    for suite, tasks in HELD_OUT.items():
        rows=[dict(task_id=i, demo=0, condition='S',score=.5) for i in sorted(tasks|TRAIN_TASKS[suite])]
        test=repair_partition(rows,suite)
        train=repair_partition(rows,suite,training=True)
        assert {r['task_id'] for r in test} == tasks
        assert {r['task_id'] for r in train} == TRAIN_TASKS[suite]
        assert not tasks & TRAIN_TASKS[suite]
    pooled=[r for suite in HELD_OUT for r in namespaced([dict(task_id=4,demo=0,condition='S',score=.5)],suite)]
    assert len(clusters(pooled)) == len(HELD_OUT)
    assert repair_partition(rows,'libero_object') == rows
    assert repair_partition(rows,'libero_object',training=True) == []
