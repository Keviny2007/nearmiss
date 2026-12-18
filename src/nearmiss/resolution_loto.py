"""Re-declared LOTO prediction, before running the revised test on real scores.

Primary: across placement suites, a displacement reader has lower leave-one-
task-out (LOTO) prediction MSE on centimetres than on boundary multiples.
A tolerance-scaled reader has lower MSE on multiples. D = MSE_multiple - MSE_cm
is positive for the displacement prediction. Per-suite estimates and raw-score
fits are secondary. Keep the previous between-task variance analysis as legacy.

Use the original per-task multiple bins and eight-instance minimum. Normalise
scores as (bin_mean - S_mean) / (largest_multiple_mean - S_mean). Require S and
the global largest designed multiple (4) plus an interior bin; exclude tasks
with endpoint difference smaller than 1e-6 in magnitude. Do not clip normalised
scores. Endpoint normalisation is part of the specified estimand, including for
the held-out task: LOTO tests shape sharing conditional on its known endpoints,
not prospective prediction without task calibration. Normalisation can remove
scale information for linear displacement readers; a saturating displacement
reader is the identifiable synthetic positive control, and a linear reader is
an explicit limitation/negative control.

For each fold, fit weighted PAV on the other tasks, increasing for normalised
scores and decreasing for raw scores. Each training task has total weight one;
combine exact x ties before PAV. Predict with linear interpolation only within
training support. Evaluate BOTH axes on the SAME held-out points: the
intersection of their supported points. Require at least two such points per
fold, include eligible endpoints, average squared error within each held-out
task, then average tasks equally. Require three tasks. Record fold support and
coverage; absent support on either axis makes the comparison unestimable.

Bootstrap whole instances within tasks, jointly across axes. Recompute bin
means, coordinates, endpoint normalisation, fits, and shared evaluation masks;
keep the original eligible task/bin set. Missing endpoints, bins, or fold
support invalidate a replicate and are counted. The percentile CI is conditional
on estimability and on these tasks. Permute whole task cm-coordinate profiles
against score-versus-multiple profiles, interpolating donor coordinates only
within donor multiple support, and recompute BOTH errors on the shared mask.
Use the previous two-sided null-median-centred permutation p-value. The multiple
error can now change under permutation because the paired evaluation mask can
change. This is a scale-assignment null, not proof of either causal mechanism.

Verdict: CI wholly positive = holds, wholly negative = fails, otherwise
inconclusive. The permutation p-value is reported separately with no adjustment
for multiple comparisons. Eligibility is based on data availability, not the
per-suite judge-functionality screen, for the cross-suite mechanism test.
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np
from scipy.optimize import isotonic_regression
from nearmiss.resolution import MIN_INST, clusters, interval, matched_rows, resample, task_curves

MAX_MULTIPLE = 4.0
DENOM_EPS = 1e-6
MIN_TASKS = 3


def namespaced(rows, suite):
    """Keep suite identity in all existing estimators' (task_id, demo) keys."""
    return [{**r, 'suite': suite, 'original_task_id': r['task_id'],
             'task_id': f"{suite}:{r['task_id']}"} for r in rows]


def prepare(curves, normalised=True):
    out, excluded = {}, {}
    for task, c in curves.items():
        if 0.0 not in c['multiple'] or MAX_MULTIPLE not in c['multiple'] or len(c['multiple']) < 3:
            excluded[task] = 'missing S, largest multiple, or interior bin'
            continue
        s = c['y'][c['multiple'].index(0.0)]
        endpoint = c['y'][c['multiple'].index(MAX_MULTIPLE)]
        denom = endpoint-s
        # Match task eligibility between primary and sensitivity analyses.
        if abs(denom) < DENOM_EPS:
            excluded[task] = 'near-zero endpoint difference'
            continue
        out[task] = {**c, 'y': ((np.array(c['y'])-s)/denom).tolist() if normalised else c['y'],
                     's_mean': s, 'largest_mean': endpoint, 'endpoint_difference': denom}
    return out, excluded


def fit_axis(curves, axis, increasing):
    x, y, weights = [], [], []
    for c in curves.values():
        x.extend(c[axis]); y.extend(c['y']); weights.extend([1/len(c['y'])]*len(c['y']))
    unique, inverse = np.unique(x, return_inverse=True)
    w = np.bincount(inverse, weights=weights)
    target = np.bincount(inverse, weights=np.array(weights)*y)/w
    smooth = isotonic_regression(target, weights=w, increasing=increasing).x
    return unique, smooth


def loto_errors(curves, normalised=True):
    if len(curves) < MIN_TASKS:
        return None
    folds = {}
    for task, held in curves.items():
        train = {k: c for k, c in curves.items() if k != task}
        fits = {axis: fit_axis(train, axis, normalised) for axis in ('multiple', 'cm')}
        supported = np.ones(len(held['y']), dtype=bool)
        for axis, (x, _) in fits.items():
            hx = np.array(held[axis])
            supported &= (hx >= x[0]) & (hx <= x[-1])
        if supported.sum() < 2:
            return None
        fold = dict(n_points=int(supported.sum()), n_available=len(held['y']),
                    evaluated_multiples=np.array(held['multiple'])[supported].tolist())
        for axis, (x, y) in fits.items():
            pred = np.interp(np.array(held[axis])[supported], x, y)
            fold[axis] = float(np.mean((pred-np.array(held['y'])[supported])**2))
        folds[task] = fold
    em = float(np.mean([v['multiple'] for v in folds.values()]))
    ec = float(np.mean([v['cm'] for v in folds.values()]))
    return dict(mse_multiple=em, mse_cm=ec, difference=em-ec, folds=folds,
                n_evaluated=sum(v['n_points'] for v in folds.values()),
                n_available=sum(v['n_available'] for v in folds.values()))


def restrict(curves, template):
    out = {}
    for task, c in template.items():
        if task not in curves or not set(c['multiple']).issubset(curves[task]['multiple']):
            return None
        indices = [curves[task]['multiple'].index(x) for x in c['multiple']]
        out[task] = {a: [curves[task][a][i] for i in indices] for a in ('multiple', 'cm', 'y')}
    return out


def loto(rows, normalised=True, n_boot=1000, n_perm=999, seed=0):
    bins = task_curves(rows, 'mean_score')
    curves, excluded = prepare(bins, normalised)
    for task in {str(r['task_id']) for r in rows} - set(bins):
        excluded[task] = 'insufficient eligible bins or non-null offsets'
    excluded = dict(sorted(excluded.items()))
    point = loto_errors(curves, normalised)
    out = dict(normalised=normalised, n_tasks=len(curves), curves=curves, excluded_tasks=excluded,
               normalisation_diagnostics=dict(
                   min_abs_endpoint_difference=min((abs(c['endpoint_difference']) for c in curves.values()), default=None),
                   max_abs_response=max((abs(y) for c in curves.values() for y in c['y']), default=None),
                   n_raw_endpoint_increases=sum(c['endpoint_difference'] > 0 for c in curves.values())))
    if point is None:
        return {**out, 'status': 'insufficient data/support', 'difference': None, 'verdict': 'inconclusive'}
    by_task = defaultdict(list)
    for r in matched_rows(rows)[0]:
        if str(r['task_id']) in curves:
            by_task[str(r['task_id'])].append(r)
    groups = [clusters(by_task[k]) for k in sorted(by_task)]
    rng = np.random.default_rng(seed)
    boots, bm, bc = [], [], []
    for _ in range(n_boot):
        rr = [r for gg in groups for r in resample(gg, rng)]
        cb = restrict(task_curves(rr, 'mean_score', min_inst=1), curves)
        if cb is None:
            continue
        cb, _ = prepare(cb, normalised)
        if set(cb) != set(curves):
            continue
        stat = loto_errors(cb, normalised)
        if stat is not None:
            boots.append(stat['difference']); bm.append(stat['mse_multiple']); bc.append(stat['mse_cm'])
    null = []
    keys = list(curves)
    for _ in range(n_perm):
        permuted = {}
        for k, donor in zip(keys, rng.permutation(keys)):
            c, d = curves[k], curves[donor]
            if min(c['multiple']) < min(d['multiple']) or max(c['multiple']) > max(d['multiple']):
                break
            permuted[k] = {**c, 'cm': np.interp(c['multiple'], d['multiple'], d['cm']).tolist()}
        if len(permuted) == len(keys):
            stat = loto_errors(permuted, normalised)
            if stat is not None:
                null.append(stat['difference'])
    center = float(np.median(null)) if null else None
    p = ((1+sum(abs(v-center) >= abs(point['difference']-center) for v in null))/(1+len(null))
         if null else None)
    ci = interval(boots)
    verdict = ('holds' if ci[0] is not None and ci[0] > 0 else
               'fails' if ci[1] is not None and ci[1] < 0 else 'inconclusive')
    return dict(out, **point, status='estimated', difference_ci=ci,
                mse_multiple_ci=interval(bm), mse_cm_ci=interval(bc), n_boot_valid=len(boots),
                bootstrap_differences=boots, permutation_p=p, n_perm_valid=len(null),
                permutation_null_ci=interval(null), permutation_null_median=center,
                verdict=verdict)
