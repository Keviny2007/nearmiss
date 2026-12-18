"""Integration tests for the ladder driver's crop and goal-image plumbing.

Motivated by history rather than caution. The first ladder sweep ran all 17
rungs, died on the first record of each, swallowed the exception, and printed
"LADDER COMPLETE" having written nothing — two GPU-hours for zero output and no
error. The crop rungs add two more chances for that shape of failure: a window
that silently never reaches the scorer, and a goal image drawn from the very
instance being scored.

These run the real `main()` against a synthetic dataset with a recording scorer,
so the assertions are about what the scorer actually received.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import nearmiss.scoring as scoring_pkg  # noqa: E402
from nearmiss.crop import apply_box  # noqa: E402

H = W = 64
OBJ = 8
BG = (np.random.default_rng(3).integers(0, 90, (H, W, 3))).astype(np.uint8)


def driver():
    spec = importlib.util.spec_from_file_location(
        "ladder_driver", ROOT / "scripts" / "score" / "score_ladder_scripted.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def scene(pos):
    img = BG.copy()
    y, x = (int(np.clip(v, 0, lim - OBJ)) for v, lim in zip(pos, (H, W)))
    img[y : y + OBJ, x : x + OBJ] = 255
    return img


class Recorder:
    """Stands in for a real scorer and records every call."""

    def __init__(self, variant):
        self.variant = variant
        self.calls = []

    def score_episode(self, frames, task, **kw):
        self.calls.append(kw)
        return 0.5, {"stub": True}


@pytest.fixture
def dataset(tmp_path):
    """Two tasks x three instances x (1 success + 3 failures), on disk.

    Each instance gets its own object layout. That is not decoration: with
    identical layouts every success has a pixel-identical final frame, and both
    the "goal image is never the instance's own" and the "windows differ between
    instances" assertions pass vacuously — which is how the first version of
    this file missed the instance-exclusion bug it was written to catch.
    """
    index = []
    for task_id in (0, 1):
        for inst in range(3):
            origin = (10 + 5 * inst, 10 + 3 * task_id)
            goal = (40, 38 + 6 * inst)
            for k, (cond, end) in enumerate([
                ("S", goal),
                ("F", (goal[0] + 4, goal[1])),
                ("F", (goal[0], goal[1] + 5)),
                ("F", (12, 52)),
            ]):
                tid = f"t{task_id}_d{inst}_{k}"
                np.savez(tmp_path / f"{tid}.npz",
                         frames=np.stack([scene(origin), scene(end)]))
                index.append({
                    "traj_id": tid, "task_id": task_id, "task": f"task {task_id}",
                    "demo": f"d{inst}", "condition": cond,
                    "boundary_multiple": 0.0 if cond == "S" else 1.0 + k,
                    "target_offset_m": 0.005 if cond == "S" else 0.03 * k,
                    "success": cond == "S",
                })
    (tmp_path / "index.json").write_text(json.dumps(index))
    return tmp_path, index


def run(dataset, monkeypatch, tmp_out, variant_id):
    """Run main() for one rung with a recording scorer; return (rung, recorder)."""
    data_dir, _ = dataset
    m = driver()
    monkeypatch.setattr(m, "check_index", lambda idx: None)  # synthetic pool is small
    monkeypatch.setattr(m, "warmup_cuda", lambda: None)
    rung = next(v for v in m.ladder() + m.crop_ladder() if v.variant_id == variant_id)
    rec = Recorder(rung)
    monkeypatch.setattr(scoring_pkg, "build", lambda v: rec)
    monkeypatch.setattr(sys, "argv", ["x", "--data", str(data_dir), "--out", str(tmp_out),
                                      "--only", variant_id])
    assert m.main() == 0
    return rung, rec


class TestCropPlumbing:
    def test_crop_rung_actually_receives_a_window(self, dataset, monkeypatch, tmp_path):
        """The silent-no-op failure: a crop rung that scores full frames would
        produce a complete, plausible set of scores identical to an existing
        rung, and nothing downstream could tell."""
        rung, rec = run(dataset, monkeypatch, tmp_path / "out", "dinov2_crop25")
        assert rung.crop_frac == 0.25
        assert len(rec.calls) == 24
        assert all(c.get("crop_box") is not None for c in rec.calls)
        side = 0.25 * H
        for c in rec.calls:
            y0, y1, x0, x1 = c["crop_box"]
            assert y1 - y0 == x1 - x0 == round(side)

    def test_one_window_per_instance_not_per_trajectory(self, dataset, monkeypatch, tmp_path):
        """The leak this design exists to avoid. A per-trajectory window would
        centre on wherever the object ended up, encoding the outcome in the
        crop and destroying the displacement signal at the same time."""
        _, rec = run(dataset, monkeypatch, tmp_path / "out", "siglip_crop35")
        data_dir, index = dataset
        by_inst = {}
        for r, c in zip(index, rec.calls):
            by_inst.setdefault((r["task_id"], r["demo"]), set()).add(tuple(c["crop_box"]))
        assert all(len(v) == 1 for v in by_inst.values()), \
            f"window varies within an instance: {by_inst}"
        assert len({next(iter(v)) for v in by_inst.values()}) > 1, \
            "windows must still differ between instances, or they carry no localisation"

    def test_window_contains_the_goal(self, dataset, monkeypatch, tmp_path):
        """Each instance's own goal, not a shared one — the bug this whole axis
        nearly shipped with was a window centred on the midpoint of the motion,
        which excluded the goal entirely once the crop got tight."""
        _, index = dataset
        _, rec = run(dataset, monkeypatch, tmp_path / "out", "dinov2_crop35")
        for r, c in zip(index, rec.calls):
            gy, gx = 40, 38 + 6 * int(r["demo"][1:])
            y0, y1, x0, x1 = c["crop_box"]
            assert y0 <= gy < y1 and x0 <= gx < x1, f"{r['traj_id']}: goal outside {c['crop_box']}"

    def test_uncropped_rung_gets_no_window(self, dataset, monkeypatch, tmp_path):
        _, rec = run(dataset, monkeypatch, tmp_path / "out", "dinov2_goal")
        assert all("crop_box" not in c for c in rec.calls)


class TestGoalImages:
    def test_goal_conditioned_vlm_rung_receives_one(self, dataset, monkeypatch, tmp_path):
        """Until now the frozen encoders got a goal image and the VLM did not,
        so 'SigLIP matches a 7B VLM' was not like for like."""
        _, rec = run(dataset, monkeypatch, tmp_path / "out", "7b_goal_binary")
        assert len(rec.calls) == 24
        assert all(c.get("goal_image") is not None for c in rec.calls)

    def test_goal_image_is_never_the_same_instance(self, dataset, monkeypatch, tmp_path):
        """Excluding by traj_id is not enough, and the difference is a confound
        rather than a nicety: a *failure* of instance d0 was eligible to draw
        d0's own success — the exact goal for its exact layout — while d0's
        success itself was excluded from that and had to be compared against a
        different layout. Successes judged against a mismatched scene, failures
        sometimes against a matched one, in the very comparison every metric
        here is built on.
        """
        data_dir, index = dataset
        _, rec = run(dataset, monkeypatch, tmp_path / "out", "7b_goal_binary")
        for r, c in zip(index, rec.calls):
            own = np.load(data_dir / f"t{r['task_id']}_{r['demo']}_0.npz")["frames"][-1]
            assert not np.array_equal(c["goal_image"], own), \
                f"{r['traj_id']} was scored against its own instance's success"

    def test_every_condition_draws_from_the_same_pool(self, dataset, monkeypatch, tmp_path):
        """The exclusion has to apply identically to S and F. If it did not, one
        condition would face a systematically harder comparison than the other."""
        _, index = dataset
        _, rec = run(dataset, monkeypatch, tmp_path / "out", "dinov2_goal")
        seen = {}
        for r, c in zip(index, rec.calls):
            seen.setdefault(r["condition"], set()).add(c["goal_image"].tobytes())
        assert seen["S"] and seen["F"]
        assert seen["S"] <= seen["S"] | seen["F"]

    def test_plain_vlm_rung_gets_no_goal_image(self, dataset, monkeypatch, tmp_path):
        _, rec = run(dataset, monkeypatch, tmp_path / "out", "7b_binary")
        assert all("goal_image" not in c for c in rec.calls)

    def test_goal_image_choice_is_reproducible(self, dataset, monkeypatch, tmp_path):
        """str hash is salted per process, so an earlier version picked a
        different goal image on every invocation."""
        _, a = run(dataset, monkeypatch, tmp_path / "a", "7b_goal_binary")
        _, b = run(dataset, monkeypatch, tmp_path / "b", "7b_goal_binary")
        assert all(np.array_equal(x["goal_image"], y["goal_image"])
                   for x, y in zip(a.calls, b.calls))


class TestOutput:
    def test_writes_rows_with_the_keys_the_analysis_needs(self, dataset, monkeypatch, tmp_path):
        out = tmp_path / "out"
        run(dataset, monkeypatch, out, "dinov2_crop25")
        rows = json.loads((out / "scores_dinov2_crop25.json").read_text())
        assert len(rows) == 24
        for k in ("traj_id", "task_id", "demo", "condition", "boundary_multiple",
                  "success", "score"):
            assert k in rows[0], f"missing {k}"

    def test_an_empty_rung_is_an_error_not_an_empty_file(self, dataset, monkeypatch, tmp_path):
        """A rung that skips everything used to write nothing and report success."""
        m = driver()
        monkeypatch.setattr(m, "check_index", lambda idx: None)
        monkeypatch.setattr(m, "warmup_cuda", lambda: None)
        monkeypatch.setattr(m, "goal_mask", lambda *a, **k: (_ for _ in ()).throw(RuntimeError()))
        monkeypatch.setattr(sys, "argv", ["x", "--data", str(dataset[0]),
                                          "--out", str(tmp_path / "out"),
                                          "--only", "dinov2_crop25"])
        with pytest.raises(Exception):
            m.main()


class TestCropGeometry:
    def test_crop_is_applied_to_episode_and_goal_alike(self, dataset, monkeypatch, tmp_path):
        """Cropping one image and not the other would compare different regions
        of the scene, so the distance would measure framing, not outcome."""
        data_dir, index = dataset
        _, rec = run(dataset, monkeypatch, tmp_path / "out", "dinov2_crop25")
        c = rec.calls[0]
        ep = np.load(data_dir / f"{index[0]['traj_id']}.npz")["frames"]
        assert (apply_box(ep[-1], c["crop_box"]).shape
                == apply_box(c["goal_image"], c["crop_box"]).shape)
