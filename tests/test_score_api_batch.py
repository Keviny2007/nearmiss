"""The batch path end to end against a stub Batches client (no network)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "score"))
import score_api_batch  # noqa: E402


class StubBatches:
    def __init__(self, replies):
        self.replies, self.created = replies, []

    def create(self, requests):
        self.created.append(requests)
        return SimpleNamespace(id=f"batch{len(self.created)}")

    def retrieve(self, bid):
        return SimpleNamespace(processing_status="ended", request_counts=SimpleNamespace(
            succeeded=1, errored=0, expired=0, processing=0))

    def results(self, bid):
        for req in self.created[int(bid[5:]) - 1]:
            text = self.replies.get(req["custom_id"])
            if text is None:
                yield SimpleNamespace(custom_id=req["custom_id"],
                                      result=SimpleNamespace(type="errored"))
                continue
            msg = SimpleNamespace(content=[SimpleNamespace(type="text", text=text)],
                                  usage=SimpleNamespace(input_tokens=900, output_tokens=100),
                                  stop_reason="end_turn", model=req["params"]["model"])
            yield SimpleNamespace(custom_id=req["custom_id"],
                                  result=SimpleNamespace(type="succeeded", message=msg))


def test_batch_rows_match_requests(tmp_path, monkeypatch):
    pool = tmp_path / "libero_goal"
    pool.mkdir()
    index = []
    for i, cond in enumerate(["S", "F", "F"]):
        tid = f"t0_demo_{i}_{cond}"
        np.savez_compressed(pool / f"{tid}.npz", frames=np.zeros((16, 32, 32, 3), np.uint8))
        index.append({"traj_id": tid, "task_id": 0, "task": "put the bowl on the plate",
                      "demo": f"demo_{i}", "condition": cond, "boundary_multiple": 1.0,
                      "target_offset_m": 0.01, "success": cond == "S"})
    (pool / "index.json").write_text(json.dumps(index))
    stub = StubBatches({"r0": "**Score: 5**\nFrames 1–4 show the grasp.", "r1": "2"})
    from nearmiss.scoring import claude
    monkeypatch.setattr(claude.ClaudeVLMScorer, "_get_client",
                        lambda self: SimpleNamespace(messages=SimpleNamespace(batches=stub)))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--prompt", "zero_shot", "--data", str(pool),
                                      "--out", str(out), "--tag", "t", "--max-mb", "0.0001"])
    assert score_api_batch.main() == 0
    assert len(stub.created) == 3  # the tiny size cap forces one request per batch
    req = stub.created[0][0]["params"]
    assert req["output_config"] == {"effort": "medium"} and req["model"] == "claude-opus-5-5"
    assert [b["type"] for b in req["messages"][0]["content"]] == ["image"] * 8 + ["text"]
    rows = json.loads((out / "scores_claude_opus_5_5_zs__libero_goal.json").read_text())
    assert [r["traj_id"] for r in rows] == [r["traj_id"] for r in index]
    assert rows[0]["score"] == 1.0 and rows[1]["score"] == 0.25
    assert np.isnan(rows[2]["score"]) and rows[2]["error"] == "errored"
    assert rows[0]["text"].startswith("**Score: 5**")
    state = json.loads((out / "batch_state_t.json").read_text())
    assert state["batches"] == ["batch1", "batch2", "batch3"]


# ---- the OpenAI batch path and the *_tol prompts ----------------------------

class StubOpenAI:
    """files.create / batches.create / batches.retrieve / files.content, answering from `replies` by custom_id."""

    def __init__(self, replies):
        self.replies, self.inputs, self.jobs = replies, {}, []
        self.files = SimpleNamespace(create=self._file_create, content=self._file_content)
        self.batches = SimpleNamespace(create=self._batch_create, retrieve=self._batch_retrieve)

    def _file_create(self, file, purpose):
        assert purpose == "batch"
        fid = f"file{len(self.inputs)}"
        self.inputs[fid] = [json.loads(x) for x in file.read().decode().splitlines()]
        return SimpleNamespace(id=fid)

    def _batch_create(self, input_file_id, endpoint, completion_window, metadata):
        assert endpoint == "/v1/chat/completions" and completion_window == "24h"
        self.jobs.append(input_file_id)
        return SimpleNamespace(id=f"job{len(self.jobs) - 1}")

    def _batch_retrieve(self, bid):
        fid = self.jobs[int(bid[3:])]
        n = len(self.inputs[fid])
        return SimpleNamespace(status="completed", output_file_id=f"out_{fid}", error_file_id=None,
                               errors=None, request_counts=SimpleNamespace(completed=n, failed=0, total=n))

    def _file_content(self, fid):
        lines = []
        for req in self.inputs[fid.removeprefix("out_")]:
            text = self.replies.get(req["custom_id"])
            if text is None:
                lines.append({"custom_id": req["custom_id"], "response": {"status_code": 400, "body": {}},
                              "error": {"message": "bad request"}})
                continue
            body = {"model": req["body"]["model"],
                    "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 700, "completion_tokens": 300}}
            lines.append({"custom_id": req["custom_id"], "response": {"status_code": 200, "body": body}})
        return SimpleNamespace(text="\n".join(json.dumps(x) for x in lines))


def make_pool(tmp_path, name, task, conds):
    pool = tmp_path / name
    pool.mkdir()
    index = []
    for i, cond in enumerate(conds):
        tid = f"{name}_{i}_{cond}"
        np.savez_compressed(pool / f"{tid}.npz", frames=np.zeros((16, 32, 32, 3), np.uint8))
        index.append({"traj_id": tid, "task_id": 0, "task": task, "demo": f"demo_{i}", "condition": cond,
                      "boundary_multiple": 1.0, "target_offset_m": 0.01, "success": cond == "S"})
    (pool / "index.json").write_text(json.dumps(index))
    return pool, index


def test_openai_tolerance_batch_states_each_tasks_tolerance_and_skips_tasks_without_one(tmp_path, monkeypatch):
    with_tol, _ = make_pool(tmp_path, "libero_goal", "put the bowl on the plate", ["S", "F", "F"])
    without, _ = make_pool(tmp_path, "libero_goal_ext", "open the middle drawer of the cabinet", ["S", "F"])
    assert "put the bowl on the plate" in score_api_batch.TOLERANCE_CM
    assert "open the middle drawer of the cabinet" not in score_api_batch.TOLERANCE_CM
    stub = StubOpenAI({"r0": "4", "r1": "Rating: 2"})  # r2 errors
    from nearmiss.scoring import vlm
    monkeypatch.setattr(vlm.APIVLMScorer, "_get_client", lambda self: stub)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--model", "gpt-5.5", "--prompt", "zero_shot_tol", "--data",
                                      str(with_tol), str(without), "--out", str(out), "--tag", "t",
                                      "--max-completion-tokens", "4096"])
    assert score_api_batch.main() == 0
    reqs = [r for rs in stub.inputs.values() for r in rs]
    assert len(reqs) == 3  # the task with no tolerance is not scored
    body = reqs[0]["body"]
    assert body["model"] == "gpt-5.5" and body["max_completion_tokens"] == 4096
    assert "temperature" not in body and "logprobs" not in body
    content = body["messages"][0]["content"]
    assert [c["type"] for c in content] == ["text"] + ["image_url"] * 8
    cm = score_api_batch.TOLERANCE_CM["put the bowl on the plate"]
    assert f"within about {cm:g} cm of the center" in content[0]["text"]
    assert content[0]["text"].endswith("Answer with a single integer.")
    rows = json.loads((out / "scores_gpt_55_zs_tol__libero_goal.json").read_text())
    assert [r["score"] for r in rows[:2]] == [0.75, 0.25] and np.isnan(rows[2]["score"])
    assert rows[0]["text"] == "4" and rows[0]["tolerance_cm"] == cm and rows[0]["readout"] == "parsed"
    assert not (out / "scores_gpt_55_zs_tol__libero_goal_ext.json").exists()
    state = json.loads((out / "batch_state_t.json").read_text())
    assert state["tolerance_cm"] == {"put the bowl on the plate": cm} and state["max_completion_tokens"] == 4096


def test_the_openai_batch_body_is_what_the_synchronous_path_sends():
    from nearmiss.ladder import LadderVariant
    from nearmiss.scoring.vlm import APIVLMScorer
    sent = {}

    def create(**kw):
        sent.update(kw)
        return SimpleNamespace(model="gpt-5.5", usage=None,
                               choices=[SimpleNamespace(message=SimpleNamespace(content="Yes"), logprobs=None)])

    v = LadderVariant(variant_id="gpt_55_binary_tol", backend="api_vlm", model="gpt-5.5", prompt="binary_tol")
    sync = APIVLMScorer(v, client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    frames = np.random.default_rng(0).integers(0, 255, (16, 32, 32, 3), dtype=np.uint8)
    kw = {"tolerance": "Precision matters: within about 3 cm."}
    assert sync.score_episode(frames, "put the bowl on the plate", **kw)[0] == 1.0
    body = APIVLMScorer(v).build_body(frames, "put the bowl on the plate", **kw)
    assert body["messages"] == sent["messages"]
    assert "Precision matters: within about 3 cm.\nAnswer Yes or No." in body["messages"][0]["content"][0]["text"]


class LimitedOpenAI(StubOpenAI):
    """Rejects any batch over `limit` requests at validation, as OpenAI's enqueued-token limit does."""

    def __init__(self, replies, limit):
        super().__init__(replies)
        self.limit, self.sizes = limit, []

    def _batch_retrieve(self, bid):
        fid = self.jobs[int(bid[3:])]
        n = len(self.inputs[fid])
        self.sizes.append(n)
        if n > self.limit:
            return SimpleNamespace(status="failed", output_file_id=None, error_file_id=None,
                                   errors=SimpleNamespace(data=[SimpleNamespace(code="token_limit_exceeded")]),
                                   request_counts=SimpleNamespace(completed=0, failed=0, total=0))
        return super()._batch_retrieve(bid)


def test_sequential_openai_batches_halve_after_a_token_limit_rejection_and_cover_every_request(tmp_path, monkeypatch):
    pool, index = make_pool(tmp_path, "libero_goal", "put the bowl on the plate", ["S", "F", "F", "S", "F", "P_ok", "F"])
    stub = LimitedOpenAI({f"r{i}": str(1 + i % 5) for i in range(7)}, limit=2)
    from nearmiss.scoring import vlm
    monkeypatch.setattr(vlm.APIVLMScorer, "_get_client", lambda self: stub)
    monkeypatch.setattr(score_api_batch.time, "sleep", lambda s: None)
    out = tmp_path / "out"
    argv = ["x", "--model", "gpt-5.5", "--prompt", "zero_shot_tol", "--data", str(pool), "--out", str(out),
            "--tag", "t", "--openai-chunk", "200", "--max-completion-tokens", "4096", "--poll", "0"]
    monkeypatch.setattr(sys, "argv", argv)
    with __import__("pytest").raises(SystemExit):
        score_api_batch.main()  # 7 > 2 -> halves 200 -> ... -> 25 is the floor, and 25 > 2 still fails
    stub2 = LimitedOpenAI({f"r{i}": str(1 + i % 5) for i in range(7)}, limit=30)
    monkeypatch.setattr(vlm.APIVLMScorer, "_get_client", lambda self: stub2)
    out2 = tmp_path / "out2"
    monkeypatch.setattr(sys, "argv", [a if a != str(out) else str(out2) for a in argv])
    assert score_api_batch.main() == 0
    rows = json.loads((out2 / "scores_gpt_55_zs_tol__libero_goal.json").read_text())
    assert [r["traj_id"] for r in rows] == [r["traj_id"] for r in index]
    assert [r["score"] for r in rows] == [(i % 5) / 4 for i in range(7)]
    state = json.loads((out2 / "batch_state_t.json").read_text())
    assert sum(len(v) for v in state["chunks"].values()) == 7 and state["max_completion_tokens"] == 4096


def test_sequential_resume_submits_only_what_no_completed_batch_holds(tmp_path, monkeypatch):
    pool, index = make_pool(tmp_path, "libero_goal", "put the bowl on the plate", ["S", "F", "F", "S"])
    stub = LimitedOpenAI({f"r{i}": "5" for i in range(4)}, limit=100)
    from nearmiss.scoring import vlm
    monkeypatch.setattr(vlm.APIVLMScorer, "_get_client", lambda self: stub)
    monkeypatch.setattr(score_api_batch.time, "sleep", lambda s: None)
    out = tmp_path / "out"
    base = ["x", "--model", "gpt-5.5", "--prompt", "binary_tol", "--data", str(pool), "--out", str(out),
            "--tag", "t", "--openai-chunk", "2", "--poll", "0"]
    # A first run that dies after its first batch completes: fake it by writing that state directly.
    monkeypatch.setattr(sys, "argv", base)
    real = score_api_batch.openai_submit_sequential

    def first_chunk_only(client, scorer, make_line, cids, state, save, chunk, workdir, tag, poll):
        real(client, scorer, make_line, cids[:2], state, save, chunk, workdir, tag, poll)
        raise SystemExit("killed")
    monkeypatch.setattr(score_api_batch, "openai_submit_sequential", first_chunk_only)
    with __import__("pytest").raises(SystemExit):
        score_api_batch.main()
    monkeypatch.setattr(score_api_batch, "openai_submit_sequential", real)
    monkeypatch.setattr(sys, "argv", base + ["--resume"])
    assert score_api_batch.main() == 0
    submitted = [k for keys in json.loads((out / "batch_state_t.json").read_text())["chunks"].values() for k in keys]
    assert sorted(submitted) == ["r0", "r1", "r2", "r3"]  # nothing submitted twice
    rows = json.loads((out / "scores_gpt_55_binary_tol__libero_goal.json").read_text())
    assert len(rows) == 4
