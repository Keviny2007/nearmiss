#!/usr/bin/env python3
"""Meta-World feasibility probe — day 1 of the time-boxed replication box.

Prints the facts the harness design depends on, so the port is built against
measurements rather than remembered APIs (the Farama releases renamed tasks
and changed the reset/seeding contract relative to metaworld-v2):

  1. version and task registry naming
  2. scripted-policy success rate and episode length per candidate task
  3. determinism: replaying recorded actions from the same seed must reproduce
     the outcome and the final object position — replay-from-seed is the
     property the whole perturbation arm stands on
  4. a terminal-offset perturbation actually flips the predicate
  5. object / target position access (for target_offset_m)
  6. offscreen rendering: shape, camera names

Run in .venv-mw. Physics needs no GPU; rendering wants EGL, so run the full
probe as a short GPU job (slurm/probe_mw.sh).
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

CANDIDATES = [
    "pick-place-v3", "push-v3", "shelf-place-v3", "soccer-v3", "sweep-into-v3",
    # v2 names, in case the installed release predates the rename
    "pick-place-v2", "push-v2", "shelf-place-v2", "soccer-v2", "sweep-into-v2",
]
MAX_STEPS = 200


def make_env_and_policy(name: str):
    """Return (env_ctor, policy) under whichever API the installed release has."""
    import metaworld

    try:  # Farama 3.x: gymnasium registration
        import gymnasium as gym

        env = gym.make("Meta-World/MT1", env_name=name, seed=0)
        ctor = lambda seed: gym.make("Meta-World/MT1", env_name=name, seed=seed)  # noqa: E731
        print(f"  [{name}] constructed via gymnasium Meta-World/MT1")
    except Exception:
        mt1 = metaworld.MT1(name, seed=0)
        cls = mt1.train_classes[name]

        def ctor(seed):
            mt = metaworld.MT1(name, seed=seed)
            e = mt.train_classes[name]()
            e.set_task(mt.train_tasks[0])
            return e

        env = ctor(0)
        print(f"  [{name}] constructed via metaworld.MT1")

    from metaworld import policies

    pol_name = "Sawyer" + "".join(w.capitalize() for w in name.replace("-", " ").split()) + "Policy"
    pol_name = pol_name.replace("V2", "V2").replace("V3", "V3")
    policy = getattr(policies, pol_name)()
    return ctor, policy


def rollout(env, policy, max_steps=MAX_STEPS, actions=None, render=False):
    out = env.reset()
    obs = out[0] if isinstance(out, tuple) else out
    acts, frames, success = [], [], False
    obj_pos = tgt_pos = None
    for t in range(max_steps if actions is None else len(actions)):
        a = actions[t] if actions is not None else np.asarray(policy.get_action(obs))
        step = env.step(a)
        if len(step) == 5:
            obs, r, term, trunc, info = step
        else:
            obs, r, done, info = step
            term, trunc = done, False
        acts.append(np.asarray(a, dtype=float))
        if render:
            try:
                frames.append(np.asarray(env.render()))
            except Exception as e:
                frames.append(e)
                render = False
        if info.get("success", 0) > 0.5:
            success = True
            if actions is None:
                break
        if term or trunc:
            break
    u = getattr(env, "unwrapped", env)
    obj_pos = getattr(u, "_get_pos_objects", lambda: None)()
    tgt_pos = getattr(u, "_target_pos", None)
    return {"actions": np.array(acts), "success": success, "steps": len(acts),
            "obj_pos": obj_pos, "target_pos": tgt_pos, "frames": frames, "obs": obs}


def main() -> int:
    import metaworld

    print(f"metaworld {getattr(metaworld, '__version__', '<no __version__>')}  "
          f"python {sys.version.split()[0]}")

    working = []
    for name in CANDIDATES:
        try:
            ctor, policy = make_env_and_policy(name)
        except Exception as e:
            print(f"  [{name}] UNAVAILABLE: {type(e).__name__}: {e}")
            continue

        # success rate over 5 seeds
        n_ok, steps = 0, []
        for seed in range(5):
            env = ctor(seed)
            r = rollout(env, policy)
            n_ok += r["success"]
            steps.append(r["steps"])
            env.close()
        print(f"  [{name}] scripted policy: {n_ok}/5 succeed, steps {steps}")
        if n_ok == 0:
            continue

        # determinism: replay recorded actions from a fresh env with same seed
        env = ctor(0)
        a = rollout(env, policy)
        env.close()
        env = ctor(0)
        b = rollout(env, policy, actions=a["actions"])
        env.close()
        drift = (np.linalg.norm(np.asarray(a["obj_pos"]) - np.asarray(b["obj_pos"]))
                 if a["obj_pos"] is not None and b["obj_pos"] is not None else float("nan"))
        print(f"  [{name}] replay: success {a['success']}->{b['success']}, "
              f"obj drift {drift:.5f} m")

        # perturbation flips the predicate?
        from nearmiss.perturb import terminal_position_offset

        class _R:  # ee_path unused by terminal offset
            actions = a["actions"]
            ee_path = np.zeros((len(a["actions"]), 3))

        env = ctor(0)
        pert = terminal_position_offset(_R, 0.5, ramp_start_frac=0.5)
        c = rollout(env, policy, actions=pert)
        env.close()
        print(f"  [{name}] offset 0.5: success {a['success']}->{c['success']}, "
              f"obj {np.round(np.asarray(c['obj_pos']), 3) if c['obj_pos'] is not None else '?'} "
              f"target {np.round(np.asarray(c['target_pos']), 3) if c['target_pos'] is not None else '?'}")

        # rendering
        env = ctor(1)
        d = rollout(env, policy, max_steps=5, render=True)
        env.close()
        f0 = d["frames"][0] if d["frames"] else None
        print(f"  [{name}] render: "
              f"{f0.shape if isinstance(f0, np.ndarray) else f'FAILED: {f0}'}")
        working.append(name)

    print(f"\nWORKING TASKS: {working}")
    return 0 if working else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
