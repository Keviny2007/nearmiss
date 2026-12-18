"""Resolution and axis-collapse estimators, declared before score inspection.

Prediction: displacement readers have lower between-task curve variance on the
centimetre axis; tolerance-scaled predicate readers have lower variance on the
boundary-multiple axis. Repair is predicted to reduce D = V_multiple - V_cm
relative to its matched base model. These are exploratory predictions, not a
retroactive change to PREREGISTRATION.md.

Use the SAME per-task bins on both axes: each observed multiple is a bin, with
mean score and mean displacement as its coordinates. Include the S anchor only
for mean-score curves; S-vs-F AUROC bins contain failures only. Interpolate
linearly without extrapolation on 31 equally spaced points in the intersection
of all task supports, separately for each axis. The statistic is the mean
population variance across tasks on this grid. At least three tasks with two
bins and eight matched instances are required. Raw scores are not normalised.

Bootstrap whole (task_id, demo) clusters within tasks, jointly across bins and
axes, conditional on the observed task set and eligibility. Keep point-estimate
grids fixed; omit bootstrap replicates lacking full support and report their
count. Permute complete cm-coordinate profiles among tasks (interpolated at the
recipient's multiple bins), preserving scores and the multiple axis. This tests
whether the observed task-to-physical-scale assignment aligns curves better
than arbitrary assignments; it is NOT a generic test that one mechanism is true.
Use a two-sided, null-median-centred permutation p-value.

Coordinate-inspection correction: target_offset_m is absolute goal offset,
including nonzero S offsets; it need not increase with the multiple. Sort bins
on the selected axis before interpolation, retaining nonmonotonic profiles.
The predictions, bins, support rule and variance statistic are unchanged.

Resolution uses the existing pooled AUROC: repeat each instance's S once per
matched comparison row, including all cross-instance rankings and half-credit
ties. Isotonic fits weight bins by comparison-row count. r* is the first
OBSERVED multiple reaching a threshold (no interpolation or extrapolation).
Scalar bins require eight distinct matched instances; sparse bins remain in
the raw curves and are labelled. Non-crossing bootstrap values are right-censored beyond measured support, not
discarded. Thresholds and sample minima are fixed before real-data analysis.
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np
from scipy.optimize import isotonic_regression
from nearmiss.metrics import auroc

THRESHOLDS = (0.70, 0.75, 0.80)
MIN_INST = 8
N_GRID = 31


def matched_rows(rows):
    """h3.rung_metrics exclusion: keep comparisons only with their own S."""
    success = {(r['task_id'], r['demo']): r for r in rows if r['condition'] == 'S'}
    return [r for r in rows if (r['task_id'], r['demo']) in success], success


def clusters(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r['task_id'], r['demo'])].append(r)
    return list(by.values())


def resample(groups, rng):
    # Rename clusters so duplicate bootstrap draws retain their own S pairing.
    return [{**r, 'demo': i} for i, k in enumerate(rng.integers(len(groups), size=len(groups)))
            for r in groups[k]]


def bin_curve(rows, condition):
    rows, success = matched_rows(rows)
    bins = defaultdict(list)
    for r in rows:
        if r['condition'] == condition and r.get('boundary_multiple') is not None:
            bins[float(r['boundary_multiple'])].append(r)
    out = []
    for x, rr in sorted(bins.items()):
        out.append(dict(x=x, auroc=auroc([success[(r['task_id'], r['demo'])]['score'] for r in rr],
                                       [r['score'] for r in rr]), n_rows=len(rr),
                        n_inst=len({(r['task_id'], r['demo']) for r in rr})))
    return out


def crossing(x, y, weights, threshold):
    if not len(x):
        return None
    smooth = isotonic_regression(np.asarray(y), weights=np.asarray(weights, dtype=float)).x
    hits = np.flatnonzero(smooth >= threshold)
    return float(x[hits[0]]) if len(hits) else None


def interval(values, censored=False):
    a = np.array([np.inf if v is None else v for v in values], dtype=float)
    if not censored:
        a = a[np.isfinite(a)]
    if not len(a):
        return [None, None]
    # Order statistics avoid interpolation between finite and censored values.
    q = np.quantile(a, [.025, .975], method='inverted_cdf')
    return [float(v) if np.isfinite(v) else None for v in q]


def resolution(rows, n_boot=400, seed=0, min_inst=MIN_INST):
    rows, _ = matched_rows(rows)
    groups = clusters(rows)
    curves = {c: bin_curve(rows, c) for c in ('F', 'P_ok')}
    for curve in curves.values():
        for p in curve:
            p['scalar_eligible'] = p['n_inst'] >= min_inst
    samples = {c: [] for c in curves}
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        rr = resample(groups, rng) if groups else []
        for c, curve in curves.items():
            by_x = {p['x']: p for p in bin_curve(rr, c)}
            samples[c].append([by_x.get(p['x']) for p in curve])
    for c, curve in curves.items():
        for i, p in enumerate(curve):
            vals = [b[i]['auroc'] for b in samples[c] if b[i] is not None]
            p['ci'] = interval(vals)
            p['n_boot_valid'] = len(vals)
    f = [p for p in curves['F'] if p['scalar_eligible']]
    if f:
        smoothed = isotonic_regression(np.array([p['auroc'] for p in f]),
                                      weights=np.array([p['n_rows'] for p in f], float)).x
        for p, v in zip(f, smoothed):
            p['isotonic_auroc'] = float(v)
    scalars = {}
    for threshold in THRESHOLDS:
        value = crossing([p['x'] for p in f], [p['auroc'] for p in f],
                         [p['n_rows'] for p in f], threshold)
        # Missing bins make a replicate unestimable, not a non-crossing.
        indices = [i for i, p in enumerate(curves['F']) if p['scalar_eligible']]
        selected = [[b[i] for i in indices] for b in samples['F']]
        valid = [b for b in selected if b and all(p is not None for p in b)]
        bs = [crossing([p['x'] for p in b], [p['auroc'] for p in b],
                       [p['n_rows'] for p in b], threshold) for b in valid]
        scalars[f'{threshold:.2f}'] = dict(value=value,
            status=('reached' if value is not None else 'not reached' if f else 'insufficient data'),
            ci=interval(bs, censored=True), n_boot_valid=len(bs),
            fraction_not_reached=sum(v is None for v in bs) / len(bs) if bs else None,
            max_multiple=max((p['x'] for p in f), default=None))
    return dict(curves=curves, r_star=scalars, n_inst=len(groups))


def task_curves(rows, measure, min_inst=MIN_INST):
    rows, success = matched_rows(rows)
    by_task = defaultdict(list)
    for r in rows:
        if r.get('target_offset_m') is not None and r.get('boundary_multiple') is not None:
            by_task[str(r['task_id'])].append(r)
    out = {}
    for task, rr in sorted(by_task.items()):
        bins = defaultdict(list)
        for r in rr:
            if measure == 'mean_score' or r['condition'] == 'F':
                bins[float(r['boundary_multiple'])].append(r)
        points = []
        for multiple, bb in sorted(bins.items()):
            if len({r['demo'] for r in bb}) < min_inst:
                continue
            y = (float(np.mean([r['score'] for r in bb])) if measure == 'mean_score' else
                 auroc([success[(r['task_id'], r['demo'])]['score'] for r in bb],
                       [r['score'] for r in bb]))
            points.append((multiple, float(np.mean([r['target_offset_m'] for r in bb])) * 100, y))
        if len(points) >= 2:
            a = np.array(points)
            out[task] = dict(multiple=a[:, 0].tolist(), cm=a[:, 1].tolist(), y=a[:, 2].tolist())
    return out


def axis_points(curve, axis):
    """Sort by the selected coordinate; average y at exact coordinate ties."""
    x, inverse = np.unique(curve[axis], return_inverse=True)
    y = np.bincount(inverse, weights=curve['y']) / np.bincount(inverse)
    return x, y


def dispersion(curves, axis, grid=None):
    if len(curves) < 3:
        return None, None
    points = [axis_points(c, axis) for c in curves.values()]
    if grid is None:
        lo = max(x[0] for x, _ in points)
        hi = min(x[-1] for x, _ in points)
        if hi <= lo:
            return None, None
        grid = np.linspace(lo, hi, N_GRID)
    if any(x[0] > grid[0] or x[-1] < grid[-1] for x, _ in points):
        return None, grid
    yy = [np.interp(grid, x, y) for x, y in points]
    return float(np.var(yy, axis=0).mean()), np.asarray(grid)


def collapse(rows, measure='mean_score', n_boot=400, n_perm=499, seed=0):
    curves = task_curves(rows, measure)
    vm, gm = dispersion(curves, 'multiple')
    vc, gc = dispersion(curves, 'cm')
    out = dict(measure=measure, curves=curves, n_tasks=len(curves),
               variance_multiple=vm, variance_cm=vc)
    if vm is None or vc is None:
        return {**out, 'status': 'insufficient common support', 'difference': None}
    out.update(status='estimated', difference=vm-vc,
               grid_multiple=gm.tolist(), grid_cm=gc.tolist())
    by_task = defaultdict(list)
    for r in matched_rows(rows)[0]:
        if str(r['task_id']) in curves:
            by_task[str(r['task_id'])].append(r)
    groups = [clusters(rr) for rr in by_task.values()]
    rng = np.random.default_rng(seed)
    boots, bvm, bvc = [], [], []
    for _ in range(n_boot):
        rr = [r for gg in groups for r in resample(gg, rng)]
        bc = task_curves(rr, measure, min_inst=1)
        fixed = {}
        for k, c in curves.items():
            if k not in bc or not set(c['multiple']).issubset(bc[k]['multiple']):
                continue
            indices = [bc[k]['multiple'].index(x) for x in c['multiple']]
            fixed[k] = {a: [bc[k][a][i] for i in indices] for a in ('multiple', 'cm', 'y')}
        bc = fixed
        if set(bc) != set(curves):
            continue
        m, _ = dispersion(bc, 'multiple', gm)
        c, _ = dispersion(bc, 'cm', gc)
        if m is not None and c is not None:
            boots.append(m-c); bvm.append(m); bvc.append(c)
    null = []
    keys = list(curves)
    for _ in range(n_perm):
        permuted = {}
        for k, donor in zip(keys, rng.permutation(keys)):
            c, d = curves[k], curves[donor]
            if c['multiple'][0] < d['multiple'][0] or c['multiple'][-1] > d['multiple'][-1]:
                break
            permuted[k] = {**c, 'cm': np.interp(c['multiple'], d['multiple'], d['cm']).tolist()}
        if len(permuted) == len(keys):
            v, _ = dispersion(permuted, 'cm', gc)
            if v is not None:
                null.append(vm-v)
    center = float(np.median(null)) if null else None
    p = ((1+sum(abs(v-center) >= abs(vm-vc-center) for v in null))/(len(null)+1)
         if null else None)
    out.update(difference_ci=interval(boots), variance_multiple_ci=interval(bvm),
               variance_cm_ci=interval(bvc), n_boot_valid=len(boots),
               permutation_p=p, permutation_null_ci=interval(null),
               permutation_null_median=center, n_perm_valid=len(null),
               bootstrap_differences=boots)
    return out
