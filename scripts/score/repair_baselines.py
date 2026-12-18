#!/usr/bin/env python3
"""Amendment 6 §4's two comparison rows: the hybrid and the probe.

Both exist to contextualize the LoRA repair with cheaper alternatives trained
on the same data under the same split. Neither is a method; both are the most
boring possible versions of themselves.

  hybrid : z(base VLM score) + lambda * z(encoder goal-distance score), lambda
           fit on training tasks only (grid, maximizing training-task
           near-band AUROC — the regime the repair targets; recorded choice).
           Uses dinov2_crop50, the DINOv2 goal-distance variant scored on all
           suites. Runs locally from cached scores; no model is loaded.
  probe  : logistic regression on frozen DINOv2-base features of the final
           frame and its difference from a goal frame, trained on the
           training tasks' verified labels. Needs one GPU pass for features.

Evaluation mirrors scripts/analyze/repair_analysis.py: pooled held-out tasks of the
training suites (primary), libero_object (transfer), instance bootstrap.
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np


from nearmiss.config import HELD_OUT, TRAIN_TASKS  # noqa: E402
from nearmiss.metrics import auroc  # noqa: E402

SCORE_DIRS = {
    "libero_spatial": "results/ladder",
    "libero_goal": "results/ladder_libero_goal",
    "libero_10_r2": "results/ladder_10_r2",
    "libero_object": "results/ladder_object",
}
ENCODER = "dinov2_crop50"
VLM = "7b_binary"


def load_joined(suite: str) -> list[dict]:
    d = Path(SCORE_DIRS[suite])
    vlm = {r["traj_id"]: r for r in json.loads((d / f"scores_{VLM}.json").read_text())}
    enc = {r["traj_id"]: r for r in json.loads((d / f"scores_{ENCODER}.json").read_text())}
    out = []
    for tid, r in vlm.items():
        if tid in enc:
            out.append({**r, "vlm": r["score"], "enc": enc[tid]["score"], "suite": suite})
    return out


def band(r) -> str | None:
    if r["condition"] == "S":
        return "S"
    if r["condition"] != "F":
        return None
    m = r.get("boundary_multiple")
    if m is None:
        return None
    return "near" if m <= 1.35 else ("gross" if m >= 2.5 else None)


def band_auroc(rows, key, b) -> float:
    S = [r[key] for r in rows if band(r) == "S"]
    N = [r[key] for r in rows if band(r) == b]
    return auroc(S, N) if S and N else float("nan")


def boot_ci(rows, key, b, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    insts = sorted({(r["suite"], r["task_id"], r["demo"]) for r in rows})
    by = {}
    for r in rows:
        by.setdefault((r["suite"], r["task_id"], r["demo"]), []).append(r)
    stats = []
    for _ in range(n_boot):
        sel = [by[insts[i]] for i in rng.choice(len(insts), len(insts))]
        flat = [r for grp in sel for r in grp]
        v = band_auroc(flat, key, b)
        if v == v:
            stats.append(v)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def run_hybrid() -> dict:
    suites = list(TRAIN_TASKS)
    rows = [r for s in suites for r in load_joined(s)]
    train = [r for r in rows if r["task_id"] in TRAIN_TASKS[r["suite"]]]
    held = [r for r in rows if r["task_id"] in HELD_OUT[r["suite"]]]
    obj = load_joined("libero_object")

    mu_v, sd_v = (np.mean([r["vlm"] for r in train]), np.std([r["vlm"] for r in train]) + 1e-9)
    mu_e, sd_e = (np.mean([r["enc"] for r in train]), np.std([r["enc"] for r in train]) + 1e-9)

    def mix(rows_, lam):
        for r in rows_:
            r["hyb"] = (r["vlm"] - mu_v) / sd_v + lam * (r["enc"] - mu_e) / sd_e
        return rows_

    grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
    lam = max(grid, key=lambda l: band_auroc(mix(train, l), "hyb", "near"))
    for pool in (held, obj):
        mix(pool, lam)
    res = {"lambda": lam, "n_train": len(train), "n_held": len(held), "n_obj": len(obj)}
    for name, pool in (("held_out", held), ("libero_object", obj)):
        res[name] = {
            b: {"auroc": band_auroc(pool, "hyb", b), "ci": boot_ci(pool, "hyb", b)}
            for b in ("near", "gross")
        }
        res[name]["base_near"] = band_auroc(pool, "vlm", "near")
        res[name]["enc_near"] = band_auroc(pool, "enc", "near")
    return res


def run_probe(data_root: Path) -> dict:
    """Frozen DINOv2 features + logistic regression, the textbook version."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    enc = AutoModel.from_pretrained("facebook/dinov2-base").to(dev).eval()

    def embed(img: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            t = proc(images=Image.fromarray(img), return_tensors="pt").to(dev)
            return enc(**t).last_hidden_state[:, 0].squeeze(0).float().cpu().numpy()

    def pool_features(suite: str, tasks: set | None):
        index = json.loads((data_root / suite / "index.json").read_text())
        if tasks is not None:
            index = [r for r in index if r["task_id"] in tasks]
        succ_by_task = {}
        for r in index:
            if r["condition"] == "S":
                succ_by_task.setdefault(r["task_id"], []).append(r)
        cache: dict[str, np.ndarray] = {}

        def emb_of(rec):
            if rec["traj_id"] not in cache:
                fr = np.load(data_root / suite / f"{rec['traj_id']}.npz")["frames"]
                cache[rec["traj_id"]] = embed(fr[-1])
            return cache[rec["traj_id"]]

        out = []
        for r in index:
            pool = [s for s in succ_by_task.get(r["task_id"], [])
                    if (s["task_id"], s["demo"]) != (r["task_id"], r["demo"])]
            if not pool:
                continue
            pick = sorted(pool, key=lambda s: s["traj_id"])[
                zlib.crc32(r["traj_id"].encode()) % len(pool)]
            e, g = emb_of(r), emb_of(pick)
            out.append({**r, "suite": suite, "x": np.concatenate([e, e - g])})
        return out

    train = [r for s, t in TRAIN_TASKS.items() for r in pool_features(s, t)]
    held = [r for s, t in HELD_OUT.items() for r in pool_features(s, t)]
    obj = pool_features("libero_object", None)
    print(f"features: {len(train)} train, {len(held)} held-out, {len(obj)} object", flush=True)

    X = torch.tensor(np.stack([r["x"] for r in train]), dtype=torch.float32, device=dev)
    y = torch.tensor([float(r["success"]) for r in train], device=dev)
    mu, sd = X.mean(0), X.std(0) + 1e-6  # training stats standardize everything
    X = (X - mu) / sd
    w = torch.zeros(X.shape[1], device=dev, requires_grad=True)
    b = torch.zeros(1, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            X @ w + b, y) + 1e-3 * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)

    def score_pool(pool):
        Xp = torch.tensor(np.stack([r["x"] for r in pool]), dtype=torch.float32, device=dev)
        Xp = (Xp - mu) / sd
        with torch.no_grad():
            s = (Xp @ w + b).cpu().numpy()
        for r, v in zip(pool, s):
            r["probe"] = float(v)
        return pool

    res = {"n_train": len(train)}
    for name, pool in (("held_out", score_pool(held)), ("libero_object", score_pool(obj))):
        res[name] = {
            bnd: {"auroc": band_auroc(pool, "probe", bnd), "ci": boot_ci(pool, "probe", bnd)}
            for bnd in ("near", "gross")
        }
    return res


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["hybrid", "probe"])
    p.add_argument("--data-root", type=Path, default=Path("data/scripted"))
    p.add_argument("--out", type=Path, default=Path("results/repair"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    res = run_hybrid() if args.mode == "hybrid" else run_probe(args.data_root)
    out = args.out / f"baseline_{args.mode}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
