#!/usr/bin/env python3
"""Harvest the natural-failure arm (§4.1b, Amendment 4): closed-loop policy rollouts.

Every failure elsewhere in this project was manufactured from a successful
demonstration. This arm collects failures nobody constructed — the preregistered
policy attempting the tasks and failing on its own — so that §10 failure mode 3
(judges keying on a signature of our construction) can be tested rather than
argued about.

Everything decision-shaped here was fixed in PREREGISTRATION.md Amendment 4
before any rollout ran:

  * the policy checkpoint, by name (`openvla/openvla-7b-finetuned-libero-10`)
  * launch from the scripted arm's own init states — the same 10 tasks x 12
    demos as Amendment 3b, so the arms are paired on scene and initial
    configuration and each rollout inherits its instance's bisected boundary
  * 120 attempts, budgeted in attempts rather than yields
  * progress-based banding (`nearmiss.natural`), computed against the matched
    demonstration's replayed end-effector path
  * the §5 filter with named exclusions, reported per task

The policy wrapper reproduces the official OpenVLA LIBERO evaluation
(experiments/robot/libero/run_libero_eval.py) step for step: rotate-180 image,
JPEG round-trip + Lanczos resize to 224, 90%-area center crop (their fine-tuned
LIBERO checkpoints were trained with random-crop augmentation), the
"In: ... Out:" prompt, greedy `predict_action` with the suite's unnorm_key, and
their gripper post-processing. The two deliberate deviations are documented at
the point they occur: PIL stands in for tf.image (same operations, not
bit-identical), and the env loop is `LiberoHarness.rollout`, which already
mirrors their loop (520 max steps, 10 settle steps, same idle action, success
decided by `check_success()`).

Run under `.venv-policy`, not `.venv`: OpenVLA's remote code pins
transformers 4.40.1, which nothing else in this project can live with.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from nearmiss.envs.base import force_egl  # noqa: E402

force_egl()

from nearmiss.envs.libero import LiberoHarness, ensure_libero_config  # noqa: E402
from nearmiss.envs.targets import obj_of_interest, target_offset  # noqa: E402
from nearmiss.natural import progress_of  # noqa: E402

# Same frame budget as the scripted pools, so the judges see identical inputs.
KEEP_FRAMES = 16

POLICY_ID = "openvla/openvla-7b-finetuned-libero-10"  # Amendment 4 §1 — fixed


def subsample(frames: np.ndarray, n: int) -> np.ndarray:
    if len(frames) == 0:
        return frames
    idx = np.unique(np.linspace(0, len(frames) - 1, min(n, len(frames))).round().astype(int))
    idx[-1] = len(frames) - 1
    return frames[idx]


class OpenVLAPolicy:
    """`policy(image, language) -> 7-dof action`, faithful to the official eval.

    The harness hands us its display-corrected frame (MuJoCo's render flipped
    vertically). The official eval instead rotates the *raw* observation 180°:
    ``raw[::-1, ::-1]``. Relative to the harness frame that is one extra
    horizontal flip, applied first below. Getting this wrong does not crash —
    the policy just acts in a mirrored world and fails almost everything, which
    would silently manufacture the failure-rich harvest this arm is looking
    for. `--probe` exists to catch exactly that before the batch runs.
    """

    def __init__(self, model_id: str, suite: str, device: str = "cuda"):
        import torch
        from PIL import Image  # noqa: F401 — fail here, not mid-rollout
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        # Official eval loads flash_attention_2; sdpa is the numerically
        # equivalent fallback when flash-attn is not installed in .venv-policy.
        try:
            import flash_attn  # noqa: F401

            attn = "flash_attention_2"
        except ImportError:
            attn = "sdpa"
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_id,
            attn_implementation=attn,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).to(device)
        self.model.eval()

        # run_libero_eval.py: unnorm_key is the suite name, falling back to the
        # `_no_noops` variant the LIBERO fine-tunes were actually trained on.
        stats = getattr(self.model, "norm_stats", {}) or {}
        for key in (suite, f"{suite}_no_noops"):
            if key in stats:
                self.unnorm_key = key
                break
        else:
            raise SystemExit(
                f"no unnorm_key for suite {suite!r} in {model_id}; "
                f"available: {sorted(stats)}"
            )
        print(f"policy ready: {model_id} attn={attn} unnorm_key={self.unnorm_key}", flush=True)

    # --- image pipeline, mirroring get_libero_image + get_vla_action ----------

    @staticmethod
    def _jpeg_lanczos_224(img: np.ndarray) -> "np.ndarray":
        """resize_image() from the official eval: JPEG round-trip, Lanczos to 224.

        The round-trip is deliberate on their side — training frames lived in
        RLDS as JPEG, and they resize with lanczos3 "to match train
        preprocessing". PIL stands in for tf.image here: same operations and
        the same filter family, not bit-identical output. That approximation is
        the one this wrapper accepts rather than carrying a tensorflow
        dependency into a MuJoCo + torch environment.
        """
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=95)
        out = Image.open(buf).convert("RGB").resize((224, 224), Image.LANCZOS)
        return np.asarray(out)

    @staticmethod
    def _center_crop_224(img: np.ndarray, crop_scale: float = 0.9) -> "np.ndarray":
        """crop_and_resize() from the official eval, center box, 90% area.

        Their LIBERO fine-tunes were trained with random-crop augmentation, so
        eval center-crops to sqrt(0.9) of each side and resizes back
        (center_crop=True in their GenerateConfig). Their resize here is
        bilinear (tf.image.crop_and_resize's default), so bilinear is used
        rather than Lanczos.
        """
        from PIL import Image

        h, w = img.shape[:2]
        side_h, side_w = int(round(h * crop_scale**0.5)), int(round(w * crop_scale**0.5))
        top, left = (h - side_h) // 2, (w - side_w) // 2
        crop = img[top:top + side_h, left:left + side_w]
        return np.asarray(Image.fromarray(crop).resize((224, 224), Image.BILINEAR))

    def preprocess(self, image: np.ndarray) -> "np.ndarray":
        img = np.ascontiguousarray(image[:, ::-1])  # harness frame -> official rotate-180
        img = self._jpeg_lanczos_224(img)
        return self._center_crop_224(img)

    def __call__(self, image: np.ndarray, language: str) -> np.ndarray:
        import torch
        from PIL import Image

        pil = Image.fromarray(self.preprocess(image))
        prompt = f"In: What action should the robot take to {language.lower()}?\nOut:"
        inputs = self.processor(prompt, pil).to(self.device, dtype=torch.bfloat16)
        with torch.inference_mode():
            action = self.model.predict_action(**inputs, unnorm_key=self.unnorm_key, do_sample=False)
        action = np.asarray(action, dtype=float).reshape(-1)

        # robot_utils.py, in their order: gripper [0,1] -> {-1,+1}, then invert,
        # because LIBERO's convention for open/close is the reverse of the
        # dataset wrapper's.
        action[-1] = np.sign(2.0 * action[-1] - 1.0) or -1.0
        action[-1] = -action[-1]
        return action


def load_boundaries(trunc_index: Path) -> dict[tuple[int, str], float]:
    """Each instance's bisected truncation boundary, from the scripted arm.

    Amendment 4 §4: natural failures are banded against the boundary already
    bisected for that (task, demo) instance by the `early_termination` family.
    Instances the bisection failed on have no boundary; their rollouts still
    run (the budget is attempts) and are excluded at banding, with the reason
    named.
    """
    out: dict[tuple[int, str], float] = {}
    for r in json.loads(trunc_index.read_text()):
        b = r.get("boundary")
        if b is not None:
            out[(r["task_id"], r["demo"])] = float(b)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="LIBERO")
    # The `_dl` layout is how fetch_libero_hdf5.sh leaves the download on the cluster;
    # the probe run discovered the bare path silently yields zero attempts.
    p.add_argument("--datasets", default="data/libero_hdf5/libero_10_dl/libero_10")
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--task-ids", type=int, nargs="*", default=list(range(10)))
    p.add_argument("--n-demos", type=int, default=12)
    p.add_argument("--demo-offset", type=int, default=0,
                   help="skip this many demos per task (Amendment 5 round 2: "
                        "--demo-offset 12 --n-demos 24)")
    p.add_argument("--trunc-index", type=Path,
                   default=Path("data/scripted/libero_10_trunc_r2/index.json"))
    p.add_argument("--out", type=Path, default=Path("data/natural/libero_10"))
    p.add_argument("--policy", default=POLICY_ID)
    p.add_argument("--max-steps", type=int, default=520)   # official libero_10 budget
    p.add_argument("--settle-steps", type=int, default=10)  # official num_steps_wait
    p.add_argument("--limit", type=int, default=None,
                   help="instrument smoke: run only the first N attempts. Rollouts are "
                        "deterministic (greedy decode, seeded env), so a smoke run is a "
                        "prefix of the full harvest, not a peek at different data.")
    p.add_argument("--probe", action="store_true",
                   help="load the policy, run one rollout, print its action stats and "
                        "verdict, and exit without writing the pool")
    args = p.parse_args()

    if args.policy != POLICY_ID:
        # Permitted by Amendment 4 §1 only as a recorded deviation before rollouts.
        print(f"WARNING: policy overrides the preregistered checkpoint ({POLICY_ID}); "
              "this must be recorded as a deviation in PREREGISTRATION.md", flush=True)

    ensure_libero_config(args.repo)
    boundaries = load_boundaries(args.trunc_index)
    print(f"boundaries: {len(boundaries)} instances from {args.trunc_index}", flush=True)

    h = LiberoHarness(suite=args.suite)
    policy = OpenVLAPolicy(args.policy, args.suite)
    args.out.mkdir(parents=True, exist_ok=True)

    index: list[dict] = []
    t0 = time.time()
    n_attempted = n_success = 0

    def flush_index() -> None:
        (args.out / "index.json").write_text(json.dumps(index, indent=1))

    for task_id in args.task_ids:
        task_name = h.tasks()[task_id]
        pair = obj_of_interest(h.bddl_path(task_id))
        print(f"\n=== task {task_id}: {task_name!r} ===", flush=True)
        try:
            demos = h.load_demos(task_id, args.datasets, n=args.n_demos,
                                 offset=args.demo_offset)
        except FileNotFoundError as e:
            print(f"  SKIPPING task {task_id}: {e}", flush=True)
            continue

        for d in demos:
            if args.limit is not None and n_attempted >= args.limit:
                break
            n_attempted += 1

            # The demo's replayed end-effector path is the DTW reference for
            # progress. Replayed rather than read from the HDF5 so reference
            # and rollout come from the same simulator and observable.
            base = h.replay(task_id, d.init_state, d.actions, render=False)

            r = h.rollout(task_id, d.init_state, policy,
                          max_steps=args.max_steps, settle_steps=args.settle_steps)
            n_success += int(r.success)

            prog = progress_of(r.ee_path, base.ee_path)
            boundary = boundaries.get((task_id, d.demo_id))

            if args.probe:
                print(f"probe rollout: task {task_id} {d.demo_id} success={r.success} "
                      f"steps={r.n_steps} progress={prog.fraction:.3f} "
                      f"excluded={prog.excluded} ee_travel="
                      f"{float(np.abs(np.diff(r.ee_path, axis=0)).sum()):.3f} m", flush=True)
                h.close()
                return 0

            tid = f"t{task_id}_{d.demo_id}_nat"
            np.savez_compressed(args.out / f"{tid}.npz", frames=subsample(r.frames, KEEP_FRAMES))
            index.append({
                "traj_id": tid, "task_id": task_id, "task": task_name, "demo": d.demo_id,
                "source": "natural", "policy": args.policy,
                "condition": "S" if r.success else "F",
                "success": bool(r.success), "n_steps": r.n_steps,
                "base_replay_success": bool(base.success),
                "progress_fraction": None if not prog.usable else prog.fraction,
                "progress_magnitude": None if not prog.usable else prog.magnitude,
                "progress_excluded": prog.excluded,
                "boundary": boundary,
                # The scoring driver defaults this key to 0.0 on successes; for
                # failures it is the banding ratio where computable and None
                # where not, so nothing downstream can band an excluded rollout.
                "boundary_multiple": (
                    None if (r.success or not prog.usable or not boundary)
                    else prog.magnitude / boundary),
                "target_offset_m": target_offset(r.object_pos, pair),
                "object_pos": r.object_pos,
            })
            el = time.time() - t0
            print(f"  {d.demo_id}: success={r.success} steps={r.n_steps} "
                  f"progress={'%.2f' % prog.fraction if prog.usable else prog.excluded} "
                  f"({n_attempted} attempts, {el:.0f}s)", flush=True)

        flush_index()
        if args.limit is not None and n_attempted >= args.limit:
            break

    flush_index()
    h.close()

    if not index:
        # A harvest that harvested nothing is a broken instrument, not a result
        # — and its empty index must not trip the slurm guard on the real run.
        (args.out / "index.json").unlink(missing_ok=True)
        print("\nNo rollouts executed — check --datasets and task ids "
              "(scripts/generate/list_tasks.py prints which ids have demo files).")
        return 1

    fails = [x for x in index if not x["success"]]
    excl: dict[str, int] = {}
    for x in fails:
        if x["progress_excluded"]:
            excl[x["progress_excluded"]] = excl.get(x["progress_excluded"], 0) + 1
    print(f"\n=== harvested {len(index)} rollouts in {time.time()-t0:.0f}s ===")
    print(f"  attempts: {n_attempted}  successes: {n_success}  failures: {len(fails)}")
    print(f"  failures with unusable progress: {excl or 0}")
    print(f"  failures lacking a bisected boundary: "
          f"{sum(1 for x in fails if x['boundary'] is None)}")
    print(f"  index -> {args.out/'index.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
