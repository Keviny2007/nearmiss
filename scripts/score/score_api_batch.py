#!/usr/bin/env python3
"""Score pools with a hosted judge through its batch API (half price, asynchronous).

Claude goes through the Message Batches API; Gemini and OpenAI models through
their Batch APIs with JSONL input files. Requests are built, and replies parsed,
by the same scorer methods the synchronous path uses
(ClaudeVLMScorer.build_params/parse_message, GeminiVLMScorer.build_request/
parse_response, APIVLMScorer.build_body/parse_body), so the paths differ only in
transport. The *_tol prompts state each task's tolerance and score only tasks
that have one, as score_api.py --tolerance does. Rows have score_api.py's format plus the raw reply text and token
usage.

State (batch ids and the request key -> trajectory map) is written to the output
directory as each batch is submitted, so a job that dies while waiting can be
resumed with --resume without submitting (or paying for) anything twice.

Selection: all records of each pool by default; --ids restricts to a JSON file
{pool: [traj_id, ...]}; --sample N draws N records at random (seed 0) across
the pools, after any --ids restriction is applied as an exclusion with
--sample-exclude-ids.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_api import DEFAULTS, KEEP_KEYS, TOLERANCE_CM, api_ladder, tolerance_kwargs  # noqa: E402
from nearmiss.scoring import build  # noqa: E402

# $/M tokens (input, output), standard rate; both providers bill batches at half.
# The Gemini rates are promotional: gemini-4-argon's double on 2026-12-01, the
# others' on 2027-01-01.
PRICE = {"claude-opus-5-5": (4.0, 20.0),
         "gpt-5.5": (5.0, 30.0),
         "gemini-robotics-er-2-preview": (1.0, 5.0),
         "gemini-3.8-flash": (0.75, 3.75),
         "gemini-4-argon": (2.0, 10.0)}

GEMINI_DONE = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED",
               "JOB_STATE_EXPIRED"}
OPENAI_DONE = {"completed", "failed", "expired", "cancelled"}


def claude_submit(client, scorer, items, state, save, max_mb):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    chunk, size = [], 0.0

    def submit():
        nonlocal chunk, size
        if not chunk:
            return
        batch = client.messages.batches.create(requests=chunk)
        state["batches"].append(batch.id)
        save()
        print(f"  submitted {batch.id}: {len(chunk)} requests, {size:.0f} MB", flush=True)
        chunk, size = [], 0.0

    for cid, frames, task, kw in items:
        params = scorer.build_params(frames, task, **kw)
        mb = len(json.dumps(params)) / 1e6
        if chunk and size + mb > max_mb:
            submit()
        chunk.append(Request(custom_id=cid, params=MessageCreateParamsNonStreaming(**params)))
        size += mb
    submit()


def claude_collect(client, scorer, state, poll):
    """Yield (key, (score, raw) or None, error or None) once every batch has ended."""
    for bid in state["batches"]:
        while True:
            b = client.messages.batches.retrieve(bid)
            if b.processing_status == "ended":
                break
            print(f"  {bid}: {b.processing_status}, {b.request_counts.processing} processing",
                  flush=True)
            time.sleep(poll)
        print(f"  {bid}: ended — succeeded {b.request_counts.succeeded}, errored "
              f"{b.request_counts.errored}, expired {b.request_counts.expired}", flush=True)
    for bid in state["batches"]:
        for res in client.messages.batches.results(bid):
            if res.result.type == "succeeded":
                yield res.custom_id, scorer.parse_message(res.result.message), None
            else:
                yield res.custom_id, None, res.result.type


def gemini_submit(client, scorer, items, state, save, max_mb, workdir, tag):
    """One JSONL input file per job; each file is deleted once its job exists."""
    lines, size = [], 0.0

    def submit():
        nonlocal lines, size
        if not lines:
            return
        k = len(state["batches"])
        path = workdir / f"batch_input_{tag}_{k}.jsonl"
        path.write_text("".join(lines))
        up = client.files.upload(file=str(path),
                                 config={"display_name": path.stem, "mime_type": "jsonl"})
        job = client.batches.create(model=scorer.variant.model, src=up.name,
                                    config={"display_name": f"nearmiss_{tag}_{k}"})
        state["files"].append(up.name)
        state["batches"].append(job.name)
        save()
        path.unlink()
        print(f"  submitted {job.name}: {len(lines)} requests, {size:.0f} MB", flush=True)
        lines, size = [], 0.0

    for cid, frames, task, kw in items:
        line = json.dumps({"key": cid, "request": scorer.build_request(frames, task, **kw)}) + "\n"
        mb = len(line) / 1e6
        if lines and size + mb > max_mb:
            submit()
        lines.append(line)
        size += mb
    submit()


def gemini_collect(client, scorer, state, poll):
    """Yield (key, (score, raw) or None, error or None) once every job has finished."""
    jobs = []
    for name in state["batches"]:
        while True:
            job = client.batches.get(name=name)
            st = job.state.name
            if st in GEMINI_DONE:
                break
            print(f"  {name}: {st}", flush=True)
            time.sleep(poll)
        note = "" if st == "JOB_STATE_SUCCEEDED" else f" — {getattr(job, 'error', None)}"
        print(f"  {name}: {st}{note}", flush=True)
        jobs.append(job)
    for job in jobs:
        dest = getattr(job, "dest", None)
        if job.state.name != "JOB_STATE_SUCCEEDED" or not (dest and dest.file_name):
            continue
        for line in client.files.download(file=dest.file_name).decode("utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("response") is not None:
                yield rec.get("key"), scorer.parse_response(rec["response"]), None
            else:
                yield rec.get("key"), None, json.dumps(rec.get("error") or rec.get("status")
                                                       or rec)[:300]


def openai_submit(client, scorer, items, state, save, max_mb, workdir, tag):
    """One JSONL input file per batch (OpenAI caps a file at 200 MB); each local file is deleted once its batch exists."""
    lines, size = [], 0.0

    def submit():
        nonlocal lines, size
        if not lines:
            return
        k = len(state["batches"])
        path = workdir / f"batch_input_{tag}_{k}.jsonl"
        path.write_text("".join(lines))
        with path.open("rb") as fh:
            up = client.files.create(file=fh, purpose="batch")
        job = client.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions",
                                    completion_window="24h",
                                    metadata={"description": f"nearmiss_{tag}_{k}"})
        state["files"].append(up.id)
        state["batches"].append(job.id)
        save()
        path.unlink()
        print(f"  submitted {job.id}: {len(lines)} requests, {size:.0f} MB", flush=True)
        lines, size = [], 0.0

    for cid, frames, task, kw in items:
        line = json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions",
                           "body": scorer.build_body(frames, task, **kw)}) + "\n"
        mb = len(line) / 1e6
        if lines and size + mb > max_mb:
            submit()
        lines.append(line)
        size += mb
    submit()


def openai_collect(client, scorer, state, poll):
    """Yield (key, (score, raw) or None, error or None) once every batch has finished."""
    jobs = []
    for bid in state["batches"]:
        while True:
            b = client.batches.retrieve(bid)
            if b.status in OPENAI_DONE:
                break
            rc = b.request_counts
            done = f", {rc.completed}/{rc.total} done, {rc.failed} failed" if rc else ""
            print(f"  {bid}: {b.status}{done}", flush=True)
            time.sleep(poll)
        rc = b.request_counts
        note = f" — {b.errors}" if b.status != "completed" and getattr(b, "errors", None) else ""
        print(f"  {bid}: {b.status}"
              f"{f', {rc.completed} completed, {rc.failed} failed of {rc.total}' if rc else ''}{note}",
              flush=True)
        jobs.append(b)
    for b in jobs:
        for fid in (b.output_file_id, b.error_file_id):
            if not fid:
                continue
            for line in client.files.content(fid).text.splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                resp = rec.get("response") or {}
                if resp.get("status_code") == 200 and resp.get("body"):
                    yield rec.get("custom_id"), scorer.parse_body(resp["body"]), None
                else:
                    yield rec.get("custom_id"), None, json.dumps(rec.get("error") or resp)[:300]


def openai_submit_sequential(client, scorer, make_line, cids, state, save, chunk, workdir, tag, poll):
    """Submit `cids` in chunks, one batch in flight at a time, under OpenAI's enqueued-token limit.

    OpenAI rejects a whole batch at validation (`token_limit_exceeded`) when the
    tokens it estimates for the batch, plus those of batches still in progress,
    pass the organization's limit. Its estimate runs well above the tokens a
    request actually uses, so chunks start small and halve on each rejection.
    Rejected batches cost nothing. state["chunks"] maps each submitted batch to
    its request keys, so --resume re-submits only what no completed batch holds.
    """
    state.setdefault("chunks", {})
    done = set()
    for bid, keys in state["chunks"].items():  # resume: settle what was already submitted
        while True:
            b = client.batches.retrieve(bid)
            if b.status in OPENAI_DONE:
                break
            print(f"  {bid}: {b.status} (from an earlier run)", flush=True)
            time.sleep(poll)
        if b.status == "completed":
            done.update(keys)
    pending = [c for c in cids if c not in done]
    print(f"  {len(done)} requests already in completed batches, {len(pending)} to submit, "
          f"chunks of {chunk}", flush=True)
    while pending:
        keys = pending[:chunk]
        k = len(state["batches"])
        path = workdir / f"batch_input_{tag}_{k}.jsonl"
        path.write_text("".join(make_line(c) for c in keys))
        with path.open("rb") as fh:
            up = client.files.create(file=fh, purpose="batch")
        job = client.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions",
                                    completion_window="24h",
                                    metadata={"description": f"nearmiss_{tag}_{k}"})
        state["files"].append(up.id)
        state["batches"].append(job.id)
        state["chunks"][job.id] = keys
        save()
        path.unlink()
        print(f"  submitted {job.id}: {len(keys)} requests", flush=True)
        while True:
            b = client.batches.retrieve(job.id)
            if b.status in OPENAI_DONE:
                break
            time.sleep(poll)
        errors = [e.code for e in (getattr(getattr(b, "errors", None), "data", None) or [])]
        rc = b.request_counts
        if b.status == "completed":
            pending = pending[len(keys):]
            print(f"  {job.id}: completed, {rc.completed} ok, {rc.failed} failed; {len(pending)} left",
                  flush=True)
        elif b.status == "failed" and errors and set(errors) <= {"token_limit_exceeded"}:
            if chunk <= 25:
                raise SystemExit(f"{job.id}: rejected for the token limit even at {chunk} requests")
            chunk = max(25, chunk // 2)
            print(f"  {job.id}: rejected for the token limit; retrying with chunks of {chunk}", flush=True)
        else:
            raise SystemExit(f"{job.id}: {b.status} {errors} — stopping rather than resubmitting")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--prompt", choices=["binary", "zero_shot", "binary_tol", "zero_shot_tol"],
                   required=True)
    p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tag", required=True, help="names the state file")
    p.add_argument("--ids", type=Path, default=None)
    p.add_argument("--sample", type=int, default=None)
    p.add_argument("--sample-exclude-ids", type=Path, default=None)
    p.add_argument("--max-mb", type=float, default=150.0, help="per-batch request payload cap")
    p.add_argument("--max-completion-tokens", type=int, default=None,
                   help="GPT only: completion budget, hidden reasoning included (default: the "
                        "synchronous path's 1024). The *_tol prompts need more: with 1024, 2 of 48 "
                        "pilot replies would have come back empty.")
    p.add_argument("--openai-chunk", type=int, default=None,
                   help="GPT only: submit this many requests per batch, one batch at a time "
                        "(for the enqueued-token limit); halves on each rejection")
    p.add_argument("--poll", type=int, default=60)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    provider = ("claude" if args.model.startswith("claude")
                else "gemini" if args.model.startswith("gemini")
                else "openai" if args.model.startswith("gpt") else None)
    if provider is None:
        raise SystemExit("batch scoring is implemented for Claude, Gemini and GPT models only")
    tol = args.prompt.endswith("_tol")
    rung = next(v for v in api_ladder(args.model, tolerance=tol) if v.prompt == args.prompt)
    scorer = build(rung)
    if provider == "openai" and args.max_completion_tokens:
        scorer.BATCH_PARAMS = {**scorer.BATCH_PARAMS, "max_completion_tokens": args.max_completion_tokens}
    client = scorer._get_client()
    args.out.mkdir(parents=True, exist_ok=True)
    state_path = args.out / f"batch_state_{args.tag}.json"

    pools = {d.name: (d, json.loads((d / "index.json").read_text())) for d in args.data}
    selected = [(name, r) for name, (_, index) in pools.items() for r in index
                if not tol or r["task"] in TOLERANCE_CM]
    if args.ids:
        keep = {(k, t) for k, ts in json.loads(args.ids.read_text()).items() for t in ts}
        selected = [(n, r) for n, r in selected if (n, r["traj_id"]) in keep]
    if args.sample_exclude_ids:
        drop = {(k, t) for k, ts in json.loads(args.sample_exclude_ids.read_text()).items()
                for t in ts}
        selected = [(n, r) for n, r in selected if (n, r["traj_id"]) not in drop]
    if args.sample:
        selected = random.Random(0).sample(selected, min(args.sample, len(selected)))
    by_id = {f"r{i}": (n, r) for i, (n, r) in enumerate(selected)}
    print(f"{rung.variant_id}: {len(selected)} requests over {sorted(pools)}", flush=True)

    def save():
        state_path.write_text(json.dumps(state))

    def make_line(cid):
        n, r = by_id[cid]
        frames = np.load(pools[n][0] / f"{r['traj_id']}.npz")["frames"]
        return json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions",
                           "body": scorer.build_body(frames, r["task"],
                                                     **(tolerance_kwargs(r["task"]) if tol else {}))}) + "\n"

    sequential = provider == "openai" and args.openai_chunk
    if args.resume and state_path.exists():
        state = json.loads(state_path.read_text())
        if state["ids"] != {k: [n, r["traj_id"]] for k, (n, r) in by_id.items()}:
            raise SystemExit("--resume: the selection differs from the saved state")
        print(f"resuming {len(state['batches'])} batches", flush=True)
        if sequential:
            openai_submit_sequential(client, scorer, make_line, list(by_id), state, save,
                                     args.openai_chunk, args.out, args.tag, args.poll)
    elif sequential:
        if state_path.exists():
            raise SystemExit(f"{state_path} exists — pass --resume or choose another --tag")
        state = {"variant": rung.variant_id, "model": args.model, **scorer.BATCH_PARAMS,
                 "detail": scorer.detail, "ids": {k: [n, r["traj_id"]] for k, (n, r) in by_id.items()},
                 "batches": [], "files": [], "chunks": {}}
        if tol:
            state["tolerance_cm"] = {t: TOLERANCE_CM[t] for t in sorted({r["task"] for _, r in selected})}
        openai_submit_sequential(client, scorer, make_line, list(by_id), state, save,
                                 args.openai_chunk, args.out, args.tag, args.poll)
    else:
        if state_path.exists():
            raise SystemExit(f"{state_path} exists — pass --resume or choose another --tag")
        settings = ({"effort": scorer.effort} if provider == "claude" else
                    {"thinking_level": scorer.thinking_level,
                     "max_output_tokens": scorer.max_output_tokens} if provider == "gemini" else
                    {**scorer.BATCH_PARAMS, "detail": scorer.detail})
        if tol:
            settings["tolerance_cm"] = {t: TOLERANCE_CM[t] for t in sorted({r["task"] for _, r in selected})}
        state = {"variant": rung.variant_id, "model": args.model, **settings,
                 "ids": {k: [n, r["traj_id"]] for k, (n, r) in by_id.items()},
                 "batches": [], "files": []}

        items = ((cid, np.load(pools[n][0] / f"{r['traj_id']}.npz")["frames"], r["task"],
                  tolerance_kwargs(r["task"]) if tol else {})
                 for cid, (n, r) in by_id.items())
        if provider == "claude":
            claude_submit(client, scorer, items, state, save, args.max_mb)
        elif provider == "gemini":
            gemini_submit(client, scorer, items, state, save, args.max_mb, args.out, args.tag)
        else:
            openai_submit(client, scorer, items, state, save, args.max_mb, args.out, args.tag)

    if provider == "openai" and not hasattr(scorer, "usage"):
        scorer.usage = {"input_tokens": 0, "output_tokens": 0}
    collect = {"claude": claude_collect, "gemini": gemini_collect, "openai": openai_collect}[provider]
    rows_by_pool: dict[str, dict[str, dict]] = {n: {} for n in pools}
    n_parsed = n_unknown = 0
    for key, parsed, err in collect(client, scorer, state, args.poll):
        if key not in by_id:
            n_unknown += 1
            continue
        name, r = by_id[key]
        base = {k: r.get(k, DEFAULTS.get(k)) for k in KEEP_KEYS}
        if parsed is not None:
            score, raw = parsed
            n_parsed += 1
            rows_by_pool[name][r["traj_id"]] = {
                **base, "score": score, "readout": raw.get("readout"),
                "parse_failure": bool(raw.get("parse_failure")), "text": raw.get("text"),
                **{k: raw[k] for k in ("stop_reason", "finish_reason", "usage") if k in raw},
                **({"tolerance_cm": TOLERANCE_CM[r["task"]]} if tol else {})}
        else:
            rows_by_pool[name][r["traj_id"]] = {
                **base, "score": float("nan"), "readout": None, "parse_failure": True,
                "text": None, "error": err}
    for name, (_, index) in pools.items():
        rows = [rows_by_pool[name][r["traj_id"]] for r in index if r["traj_id"] in rows_by_pool[name]]
        if not rows:
            continue
        out = args.out / f"scores_{rung.variant_id}__{name}.json"
        out.write_text(json.dumps(rows))
        n_pf = sum(r["parse_failure"] for r in rows)
        print(f"  {name}: {len(rows)} rows, {n_pf} parse failures -> {out}", flush=True)
    missing = len(by_id) - sum(len(v) for v in rows_by_pool.values())
    pin, pout = PRICE.get(args.model, (float("nan"), float("nan")))
    u = scorer.usage
    per = (f"; per reply {u['input_tokens'] / n_parsed:.0f} in / {u['output_tokens'] / n_parsed:.0f} out"
           if n_parsed else "")
    print(f"tokens {u}{per}; batch cost ~${(u['input_tokens'] * pin + u['output_tokens'] * pout) / 2e6:.2f}"
          f"{f'; {missing} requests returned no result' if missing else ''}"
          f"{f'; {n_unknown} results with an unknown key' if n_unknown else ''}", flush=True)
    print("BATCH SCORING COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
