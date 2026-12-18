"""LIBERO simulator harness (§4.1a, §4.2) — the scripted arm.

This is what the truncation pilot could not do: apply a parametric intervention
to a successful trajectory, re-simulate it, and ask the simulator whether the
success predicate actually flipped. Nothing here infers a label from the
gripper channel — the label comes from `env.check_success()`.

The canonical near-miss lives here: the robot completes the whole motion and
releases the object a few centimetres from the goal. That is the case the
proposal is actually about, and it is not the same perceptual problem as
"still holding the object at the goal" (see FINDINGS.md).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .base import EnvHarness, RolloutResult, force_egl

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]


@dataclass
class Demo:
    """One recorded successful demonstration, with the state needed to replay it."""

    task_id: int
    demo_id: str
    actions: np.ndarray  # (T, 7)
    init_state: np.ndarray  # full MuJoCo sim state — exact reset, not proprio
    n_steps: int


class LiberoHarness(EnvHarness):
    """Wraps LIBERO's OffScreenRenderEnv for replay-and-verify.

    One env per task, created lazily and reused across instances: env
    construction parses the BDDL and builds the MuJoCo model, which is far more
    expensive than a reset.
    """

    def __init__(self, suite: str = "libero_spatial", image_size: int = 256, camera: str = "agentview"):
        if suite not in SUITES:
            raise ValueError(f"unknown suite {suite!r}; have {SUITES}")
        force_egl()  # must precede any MuJoCo import
        self.name = suite
        self.image_size = image_size
        self.camera = camera
        self._suite = None
        self._env = None
        self._env_task_id = None
        # Off everywhere except the rebuttal's noise-free sweep (dense_sweep.py --freeze-scene).
        self.freeze_scene = False
        self._frozen: dict | None = None
        self._scene_seed = 0

    # --- setup -------------------------------------------------------------

    @property
    def suite(self):
        if self._suite is None:
            from libero.libero import benchmark

            self._suite = benchmark.get_benchmark_dict()[self.name]()
        return self._suite

    def tasks(self) -> list[str]:
        return [self.suite.get_task(i).language for i in range(self.suite.n_tasks)]

    def _make_env(self, task_id: int):
        """Build (or reuse) the env for one task."""
        if self._env is not None and self._env_task_id == task_id:
            return self._env
        if self._env is not None:
            self._env.close()

        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        bddl = self.bddl_path(task_id)
        self._env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=self.image_size,
            camera_widths=self.image_size,
            camera_names=[self.camera],
        )
        self._env.seed(0)
        self._env_task_id = task_id
        return self._env

    def bddl_path(self, task_id: int) -> str:
        """Where a task's BDDL lives.

        Exposed because the BDDL is the authoritative source for which object is
        being manipulated and where it must end up (`nearmiss.envs.targets`),
        rather than a guess from body names.
        """
        from libero.libero import get_libero_path

        task = self.suite.get_task(task_id)
        return os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

    # --- demos -------------------------------------------------------------

    def load_demos(self, task_id: int, dataset_dir: str | Path, n: int = 50,
                   offset: int = 0) -> list[Demo]:
        """Read actions and the initial sim state from a LIBERO demo HDF5.

        `states[0]` is the full MuJoCo state, which is what makes exact replay
        possible. The LeRobot conversions carry only 8-dim proprio and cannot
        reset the simulator, which is why the pilot had to work from frames.

        `offset` skips the first demos in the numeric order, so a later round
        can draw fresh instances that share nothing with an earlier one
        (Amendment 5: round 2 uses demos 12-35 where round 1 used 0-11).
        """
        import h5py

        task = self.suite.get_task(task_id)
        path = Path(dataset_dir) / f"{Path(task.bddl_file).stem}_demo.hdf5"
        if not path.exists():
            raise FileNotFoundError(f"no demo file for task {task_id}: {path}")

        out: list[Demo] = []
        with h5py.File(path, "r") as f:
            for key in sorted(f["data"].keys(), key=lambda k: int(k.split("_")[-1]))[offset:offset + n]:
                g = f["data"][key]
                out.append(
                    Demo(
                        task_id=task_id,
                        demo_id=key,
                        actions=np.asarray(g["actions"]),
                        init_state=np.asarray(g["states"])[0],
                        n_steps=len(g["actions"]),
                    )
                )
        return out

    # --- replay ------------------------------------------------------------

    def replay(self, task_id: int, init_state: np.ndarray, actions: np.ndarray,
               render: bool = True, settle_steps: int = 0) -> RolloutResult:
        """Execute an action sequence from a fixed initial state.

        `success` is True if the task's predicate held at ANY step: LIBERO's step()
        returns the predicate as `done`, and this latches it. A rollout that passes
        through the goal and ends elsewhere therefore counts as a success, and every
        pool generated so far was labelled this way. `success_final` is the predicate
        on the final state, the one the rendered last frame shows. `success_settled`
        is the predicate after `settle_steps` idle steps, with the arm holding and the
        gripper as last commanded, in case the final instant is mid-settle. Those idle
        steps are not rendered and don't change `object_pos`.
        """
        env = self._make_env(task_id)
        if self.freeze_scene:
            env.seed(self._scene_seed)
        env.reset()
        if self.freeze_scene:
            self._restore_scene(env)
        env.set_init_state(init_state)

        frames, ee, true_steps = [], [], []
        for t, a in enumerate(actions):
            obs, _, done, _ = env.step(a.tolist() if isinstance(a, np.ndarray) else a)
            if render:
                frames.append(np.asarray(obs[f"{self.camera}_image"])[::-1])  # MuJoCo renders flipped
            ee.append(np.asarray(obs["robot0_eef_pos"]))
            if done:
                true_steps.append(t)

        final = bool(env.check_success())
        object_pos = self.object_positions()
        settled = None
        if settle_steps:
            hold = [0.0] * (len(actions[-1]) - 1) + [float(actions[-1][-1])]
            for _ in range(settle_steps):
                env.step(hold)
            settled = bool(env.check_success())
        return RolloutResult(
            frames=np.stack(frames) if frames else np.empty((0, self.image_size, self.image_size, 3), np.uint8),
            actions=np.asarray(actions),
            ee_path=np.stack(ee),
            success=final or bool(true_steps),
            n_steps=len(actions),
            object_pos=object_pos,
            success_final=final,
            success_settled=settled,
            success_steps=true_steps,
        )

    # --- holding the scene fixed --------------------------------------------

    def new_scene(self, seed: int | None = None) -> None:
        """Let the next reset draw a new scene, which later replays then keep.

        Without `seed`, scenes count up from 1, so runs that process instances in the
        same order share layouts. Pass a seed derived from the instance to avoid that.
        """
        self._frozen = None
        self._scene_seed = self._scene_seed + 1 if seed is None else seed

    def _restore_scene(self, env) -> None:
        """Undo what a reset re-samples that the saved state cannot restore.

        LIBERO's reset writes new fixture positions into the model, and a saved state
        holds only qpos and qvel, so these would otherwise differ on every replay.
        Seeding alone does not hold them on every Spatial task.
        """
        model = env.env.sim.model
        if self._frozen is None:
            self._frozen = {"body_pos": np.array(model.body_pos), "body_quat": np.array(model.body_quat)}
        model.body_pos[:] = self._frozen["body_pos"]
        model.body_quat[:] = self._frozen["body_quat"]

    # --- closed-loop rollout ------------------------------------------------

    def rollout(self, task_id: int, init_state: np.ndarray, policy,
                max_steps: int = 520, settle_steps: int = 10,
                render: bool = True) -> RolloutResult:
        """Drive the env with a policy instead of a recorded action sequence (§4.1b).

        `replay` above executes a fixed array; this asks `policy(image, language)`
        for an action each step. Everything else is deliberately identical --- same
        env, same init state, same flip, same `check_success()` verdict --- so a
        natural failure differs from a scripted one only in where its actions came
        from. Amendment 4 launches these from the scripted arm's own init states
        for exactly that reason.

        `settle_steps` idles the arm before the policy takes over. LIBERO's scene
        is still settling on the first frames after `set_init_state`, and a policy
        conditioned on those frames acts on physics that has not finished
        happening. The demos do not need this because their actions were recorded
        against the same transient.

        Termination is the simulator's, not the policy's: we stop on
        `check_success()` or `max_steps`, never on the policy signalling done.
        """
        env = self._make_env(task_id)
        env.reset()
        obs = env.set_init_state(init_state)

        language = self.tasks()[task_id]
        idle = [0.0] * 6 + [-1.0]  # neutral delta pose, gripper open
        for _ in range(settle_steps):
            obs, _, _, _ = env.step(idle)

        frames, ee, actions = [], [], []
        success = False
        for _ in range(max_steps):
            image = np.asarray(obs[f"{self.camera}_image"])[::-1]  # MuJoCo renders flipped
            action = np.asarray(policy(image, language), dtype=float).reshape(-1)
            obs, _, _, _ = env.step(action.tolist())

            if render:
                frames.append(image)
            ee.append(np.asarray(obs["robot0_eef_pos"]))
            actions.append(action)

            if env.check_success():
                success = True
                break

        return RolloutResult(
            frames=np.stack(frames) if frames else np.empty((0, self.image_size, self.image_size, 3), np.uint8),
            actions=np.asarray(actions) if actions else np.empty((0, 7)),
            ee_path=np.stack(ee) if ee else np.empty((0, 3)),
            success=bool(success),
            n_steps=len(actions),
            object_pos=self.object_positions(),
        )

    def object_positions(self) -> dict[str, list[float]]:
        """Final pose of every task object, excluding robot and fixture bodies."""
        if self._env is None:
            return {}
        sim = self._env.sim
        out = {}
        for i in range(sim.model.nbody):
            name = sim.model.body_id2name(i)
            if name and not name.startswith(("robot", "gripper", "world", "table", "mount", "controller")):
                out[name] = [float(x) for x in sim.data.body_xpos[i]]
        return out

    def verify(self, result: RolloutResult) -> bool:
        return result.success

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None
            self._env_task_id = None


def ensure_libero_config(repo_root: str | Path) -> None:
    """Put the LIBERO checkout on sys.path and point its config at it.

    Two separate problems, both silent until much later:

    The checkout has no `libero/__init__.py`, so `pip install -e .` registers
    nothing importable — `find_packages()` will not descend into a directory
    without one. It does work as a PEP 420 namespace package, but only if the
    repo root is on sys.path, so put it there rather than depending on the
    caller exporting PYTHONPATH.

    LIBERO also writes ~/.libero/config.yaml on first import and then trusts it.
    The defaults are wrong on a cluster, and the failure surfaces later as a
    missing BDDL file rather than as a config problem.
    """
    import sys

    import yaml

    repo_root = Path(repo_root).resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    cfg_dir = Path.home() / ".libero"
    cfg_dir.mkdir(exist_ok=True)
    cfg = {
        "benchmark_root": str(repo_root / "libero" / "libero"),
        "bddl_files": str(repo_root / "libero" / "libero" / "bddl_files"),
        "init_states": str(repo_root / "libero" / "libero" / "init_files"),
        "datasets": str(repo_root / "datasets"),
        "assets": str(repo_root / "libero" / "libero" / "assets"),
    }
    (cfg_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
