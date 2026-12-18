"""Known-answer tests for the displacement-selection estimators.

The claim under test is that a judge, used to *pick* among trajectories that all
genuinely succeed, systematically prefers the ones where the object moved least.
An estimator that answers that question has to distinguish three planted judges
that produce superficially similar score files:

  NULL              scores independent of displacement       -> no effect
  DISPLACEMENT      score monotone decreasing in displacement -> detected
  PREDICATE         score a function of success only          -> no effect,
                    because inside this population every trajectory succeeded

The third is the one that catches a broken estimator, and it is the reason the
population is restricted to S and P_ok in the first place. A pooled correlation
also has to be caught, so there is a fourth planted judge whose scores vary only
BETWEEN instances -- a genuine confound in the real data, since instances differ
in scene, demo and baseline object position.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def ds():
    spec = importlib.util.spec_from_file_location(
        "dsx", ROOT / "scripts" / "analyze" / "displacement_selection.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


MULTS = [0.25, 0.5, 0.75, 1.0, 1.15, 1.35]


def make(model, n_inst=40, seed=0, noise=0.01, n_pok=4):
    """Simulate a scored sweep. `model(offset_cm, failed) -> score`.

    Mirrors the real generator: each instance has one unperturbed S plus a few
    perturbed trajectories, some of which still satisfy the predicate. Instances
    carry their own boundary and their own baseline offset, and the measured
    displacement is noisy around boundary x multiplier, so displacement and
    condition overlap the way they do on disk.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_inst):
        boundary_cm = rng.uniform(2.5, 3.5)
        base_cm = rng.uniform(0.2, 2.0)  # S is not at zero in the real data either
        rows.append({"task_id": 0, "demo": f"demo_{i}", "condition": "S",
                     "traj_id": f"s{i}", "target_offset_m": base_cm / 100.0,
                     "score": float(model(base_cm, 0.0) + rng.normal(0, noise))})
        for m in MULTS[:n_pok]:
            off = max(0.05, boundary_cm * m * (1.0 + rng.normal(0, 0.18)))
            failed = 1.0 if m >= 1.0 else 0.0
            rows.append({"task_id": 0, "demo": f"demo_{i}",
                         "condition": "F" if failed else "P_ok",
                         "traj_id": f"f{i}_{m}", "target_offset_m": off / 100.0,
                         "score": float(model(off, failed) + rng.normal(0, noise))})
    return rows


NULL = lambda off, failed: 0.5
DISPLACEMENT = lambda off, failed: 0.9 - 0.08 * off
PREDICATE = lambda off, failed: 0.9 - 0.6 * failed


def run(model, **kw):
    m = ds()
    return m.analyse(make(model, **kw), n_boot=1500)


# --- (a) NULL judge: independent of displacement ------------------------------


def test_null_judge_no_concordance():
    r = run(NULL, seed=1)
    c = r["concordance"]
    assert c["lo"] < 0.5 < c["hi"], f"NULL judge flagged: {c}"


def test_null_judge_no_selection_bias():
    r = run(NULL, seed=1)
    s = r["selection"]
    assert s["lo"] < 0.0 < s["hi"], f"NULL judge flagged: {s}"
    assert abs(s["delta_cm"]) < 0.2, s


def test_null_judge_no_within_instance_rho():
    r = run(NULL, seed=1)
    s = r["spearman"]
    assert s["lo"] < 0.0 < s["hi"], f"NULL judge flagged: {s}"


# --- (b) planted displacement reader: must be detected ------------------------


def test_displacement_reader_detected_by_concordance():
    r = run(DISPLACEMENT, seed=2)
    c = r["concordance"]
    assert c["lo"] > 0.5, c
    assert c["point"] > 0.95, c  # noise is small; it should be near-perfect


def test_displacement_reader_detected_by_selection():
    r = run(DISPLACEMENT, seed=2)
    s = r["selection"]
    assert s["hi"] < 0.0, s
    # It picks the minimum of the pool, so the delta is min - mean, which is
    # about a centimetre at these offsets and definitely not a rounding artefact.
    assert s["delta_cm"] < -0.5, s
    assert s["selected_cm"] < s["random_cm"], s


def test_displacement_reader_detected_by_rho():
    r = run(DISPLACEMENT, seed=2)
    assert r["spearman"]["hi"] < 0.0, r["spearman"]
    assert r["spearman"]["point"] < -0.9, r["spearman"]


def test_displacement_reader_survives_pok_only():
    """The effect must not depend on S being in the pool."""
    m = ds()
    r = m.analyse(make(DISPLACEMENT, seed=2), pok_only=True, n_boot=1500)
    assert r["concordance"]["lo"] > 0.5, r["concordance"]
    assert r["selection"]["hi"] < 0.0, r["selection"]


def test_sign_convention_increasing_judge_is_flagged_the_other_way():
    """A judge that PREFERS large displacement must come out the opposite sign.

    Guards against a sign flip that would let a displacement-averse judge and a
    displacement-seeking one both read as 'biased toward small motions'.
    """
    r = run(lambda off, failed: 0.1 + 0.08 * off, seed=3)
    assert r["concordance"]["hi"] < 0.5, r["concordance"]
    assert r["selection"]["lo"] > 0.0, r["selection"]


# --- (c) planted predicate reader: must show no effect ------------------------


def test_predicate_reader_exact_no_effect():
    """Score depends only on success. Inside S+P_ok it is therefore constant."""
    r = run(PREDICATE, seed=4, noise=0.0)
    assert r["concordance"]["point"] == pytest.approx(0.5), r["concordance"]
    assert r["selection"]["delta_cm"] == pytest.approx(0.0, abs=1e-9), r["selection"]


def test_predicate_reader_with_noise_no_effect():
    """The realistic version: predicate plus judge noise, still no dose signal."""
    r = run(PREDICATE, seed=4, noise=0.05)
    c, s = r["concordance"], r["selection"]
    assert c["lo"] < 0.5 < c["hi"], c
    assert s["lo"] < 0.0 < s["hi"], s


def test_predicate_reader_is_separated_from_displacement_reader():
    a = run(PREDICATE, seed=5, noise=0.05)["concordance"]["point"]
    b = run(DISPLACEMENT, seed=5)["concordance"]["point"]
    assert b - a > 0.3, (a, b)


# --- pooling confound: between-instance variation must not leak in ------------


def test_between_instance_confound_is_not_mistaken_for_an_effect():
    """Scores vary only between instances; displacement varies only within.

    A pooled (row-level) correlation sees a strong negative relationship here
    purely because instances with high baseline offsets were given low scores.
    The within-instance estimator must see nothing.
    """
    rng = np.random.default_rng(7)
    rows = []
    for i in range(40):
        base = rng.uniform(0.2, 2.0)
        level = 0.9 - 0.3 * base  # instance-level score, no within-instance signal
        rows.append({"task_id": 0, "demo": f"demo_{i}", "condition": "S",
                     "traj_id": f"s{i}", "target_offset_m": base / 100.0,
                     "score": level})
        for k, m in enumerate(MULTS[:3]):
            rows.append({"task_id": 0, "demo": f"demo_{i}", "condition": "P_ok",
                         "traj_id": f"p{i}_{k}",
                         "target_offset_m": (base + 1.0 + k) / 100.0,
                         "score": level})
    m = ds()
    r = m.analyse(rows, n_boot=1500)
    assert r["concordance"]["point"] == pytest.approx(0.5), r["concordance"]
    assert r["selection"]["delta_cm"] == pytest.approx(0.0, abs=1e-9), r["selection"]

    # And confirm the confound is real: pooled over rows it looks like a
    # large negative correlation, which is exactly the wrong answer.
    off = np.array([x["target_offset_m"] for x in rows])
    sc = np.array([x["score"] for x in rows])
    pooled = np.corrcoef(off, sc)[0, 1]
    assert pooled < -0.4, pooled


# --- structural guarantees ----------------------------------------------------


def test_only_successes_enter_the_population():
    m = ds()
    rows = make(DISPLACEMENT, seed=8)
    inst = m.build_instances(rows)
    n = sum(len(v) for v in inst.values())
    expected = sum(1 for r in rows if r["condition"] in ("S", "P_ok"))
    assert n == expected
    assert any(r["condition"] == "F" for r in rows)  # the fixture does contain failures
    # and none of them reached the population: every offset in it belongs to a
    # non-F row.
    f_offsets = {round(r["target_offset_m"] * 100, 9) for r in rows if r["condition"] == "F"}
    kept = {round(o, 9) for v in inst.values() for o, _ in v}
    assert not (kept & f_offsets)


def test_null_target_offset_rows_are_dropped():
    m = ds()
    rows = make(NULL, seed=9)
    for r in rows[:10]:
        r["target_offset_m"] = None
    inst = m.build_instances(rows)
    n = sum(len(v) for v in inst.values())
    assert n == sum(1 for r in rows if r["condition"] in ("S", "P_ok")
                    and r["target_offset_m"] is not None)


def test_bootstrap_unit_is_the_instance():
    """Duplicating every row inside each instance must not shrink the interval.

    If the bootstrap were resampling rows, doubling the row count would halve
    the interval width. Resampling instances leaves the number of independent
    units unchanged.
    """
    m = ds()
    rows = make(DISPLACEMENT, seed=10, noise=0.4)
    a = m.analyse(rows, n_boot=3000)
    dup = rows + [dict(r, traj_id=r["traj_id"] + "_dup") for r in rows]
    b = m.analyse(dup, n_boot=3000)
    assert a["n_instances"] == b["n_instances"]
    wa = a["selection"]["hi"] - a["selection"]["lo"]
    wb = b["selection"]["hi"] - b["selection"]["lo"]
    assert wb > 0.6 * wa, (wa, wb)


def test_instance_concordance_hand_worked():
    m = ds()
    # less displaced scores higher in 2 of 3 pairs, so 2/3.
    pairs = [(1.0, 0.9), (2.0, 0.5), (3.0, 0.7)]
    assert m.instance_concordance(pairs) == pytest.approx(2 / 3)
    # all scores tied -> exactly the null, not an arbitrary side of it.
    assert m.instance_concordance([(1.0, 0.5), (2.0, 0.5)]) == pytest.approx(0.5)
    # pairs tied on offset carry no dose information and are dropped.
    assert m.instance_concordance([(1.0, 0.5), (1.0, 0.9)]) is None


def test_selection_ties_average_rather_than_pick_an_order():
    m = ds()
    d, sel, rnd = m.instance_selection_delta([(1.0, 0.5), (3.0, 0.5)])
    assert sel == pytest.approx(2.0) and rnd == pytest.approx(2.0)
    assert d == pytest.approx(0.0)
    d, sel, rnd = m.instance_selection_delta([(1.0, 0.9), (3.0, 0.5)])
    assert sel == pytest.approx(1.0) and d == pytest.approx(-1.0)


def test_singleton_instances_are_excluded():
    m = ds()
    rows = [{"task_id": 0, "demo": "d0", "condition": "S",
             "target_offset_m": 0.01, "score": 0.5}]
    assert m.build_instances(rows) == {}


def test_functional_judges_matches_the_screen():
    """The 7-judge pool is recomputed, not hardcoded, so it must reproduce."""
    m = ds()
    judges = m.functional_judges()
    assert len(judges) == 7, judges
    assert "smolvlm2_graded" not in judges  # the one at chance
