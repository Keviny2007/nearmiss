"""GeminiVLMScorer's request and parse, and the Gemini batch path end to end (no network)."""

import base64
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "score"))
import score_api_batch  # noqa: E402
from score_api import api_ladder  # noqa: E402

from nearmiss.scoring import build, gemini  # noqa: E402

MODEL = "gemini-robotics-er-2-preview"


def scorer(prompt):
    s = build(next(v for v in api_ladder(MODEL) if v.prompt == prompt))
    assert isinstance(s, gemini.GeminiVLMScorer)
    return s


def reply(text, finish="STOP", thought=None, camel=True, usage=(9000, 3, 500)):
    parts = ([{"text": thought, "thought": True}] if thought else []) + [{"text": text}]
    if camel:
        return {"candidates": [{"content": {"role": "model", "parts": parts},
                                "finishReason": finish}],
                "usageMetadata": {"promptTokenCount": usage[0], "candidatesTokenCount": usage[1],
                                  "thoughtsTokenCount": usage[2]},
                "modelVersion": MODEL}
    return {"candidates": [{"content": {"role": "model", "parts": parts},
                            "finish_reason": finish}],
            "usage_metadata": {"prompt_token_count": usage[0], "candidates_token_count": usage[1],
                               "thoughts_token_count": usage[2]}}


def test_rungs_route_to_gemini():
    assert [v.variant_id for v in api_ladder(MODEL)] == [
        "gemini_robotics_er_2_preview_binary", "gemini_robotics_er_2_preview_zs"]


def test_client_targets_v1beta(monkeypatch):
    seen = {}
    fake = SimpleNamespace(Client=lambda **kw: seen.update(kw) or "client")
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(genai=fake))
    monkeypatch.setitem(sys.modules, "google.genai", fake)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert scorer("binary")._get_client() == "client"
    assert seen == {"api_key": "test-key", "http_options": {"api_version": "v1beta"}}
    assert gemini.GENERATE_URL.startswith("https://generativelanguage.googleapis.com/v1beta/")


def test_request_is_rest_json_with_frames_first_and_medium_thinking():
    req = scorer("zero_shot").build_request(np.zeros((16, 32, 32, 3), np.uint8),
                                            "put the bowl on the plate")
    parts = req["contents"][0]["parts"]
    assert req["contents"][0]["role"] == "user"
    assert [list(p) for p in parts] == [["inline_data"]] * 8 + [["text"]]
    assert parts[0]["inline_data"]["mime_type"] == "image/jpeg"
    assert base64.b64decode(parts[0]["inline_data"]["data"])[:2] == b"\xff\xd8"  # a JPEG
    assert "put the bowl on the plate" in parts[-1]["text"]
    assert req["generation_config"] == {"max_output_tokens": 16000,
                                        "thinking_config": {"thinking_level": "medium"}}
    json.dumps(req)  # one batch JSONL line


def test_rating_parse_ignores_thoughts_and_counts_thinking_as_output():
    s = scorer("zero_shot")
    score, raw = s.parse_response(reply("Rating: 4", thought="Frames 1-5 show 5 steps."))
    assert score == 0.75 and raw["text"] == "Rating: 4" and not raw.get("parse_failure")
    assert raw["usage"] == {"input_tokens": 9000, "output_tokens": 503, "thought_tokens": 500}
    assert raw["thinking_level"] == "medium" and raw["finish_reason"] == "STOP"
    s.parse_response(reply("Rating: 2"))
    assert s.usage == {"input_tokens": 18000, "output_tokens": 1006, "thought_tokens": 1000}


def test_binary_parse_accepts_snake_case_fields():
    score, raw = scorer("binary").parse_response(
        reply("No. The bowl is beside the plate.", camel=False))
    assert score == 0.0 and not raw.get("parse_failure")
    assert raw["usage"]["output_tokens"] == 503


@pytest.mark.parametrize("resp", [
    reply("Rating: 4", finish="MAX_TOKENS"),
    reply("Rating: 4", finish="SAFETY"),
    {"promptFeedback": {"blockReason": "OTHER"}},
    reply("I cannot tell from these frames."),
    reply("Rating: 4\n\nRating: 2"),
])
def test_abnormal_or_ambiguous_replies_are_counted_failures(resp):
    score, raw = scorer("zero_shot").parse_response(resp)
    assert math.isnan(score) and raw["parse_failure"]


class StubGemini:
    """files.upload/download and batches.create/get, answering from `replies` by key."""

    def __init__(self, replies):
        self.replies, self.inputs, self.jobs, self.downloads = replies, {}, {}, 0
        self.files = SimpleNamespace(upload=self._upload, download=self._download)
        self.batches = SimpleNamespace(create=self._create, get=self._get)

    def _upload(self, file, config):
        assert config["mime_type"] == "jsonl"
        name = f"files/in{len(self.inputs)}"
        self.inputs[name] = [json.loads(ln) for ln in Path(file).read_text().splitlines()]
        return SimpleNamespace(name=name)

    def _create(self, model, src, config):
        name = f"batches/b{len(self.jobs)}"
        self.jobs[name] = (model, src)
        return SimpleNamespace(name=name)

    def _get(self, name):
        return SimpleNamespace(name=name, state=SimpleNamespace(name="JOB_STATE_SUCCEEDED"),
                               dest=SimpleNamespace(file_name=f"files/out_{name[8:]}"),
                               error=None)

    def _download(self, file):
        self.downloads += 1
        _, src = self.jobs["batches/" + file.split("out_")[1]]
        out = []
        for line in self.inputs[src]:
            text = self.replies.get(line["key"])
            out.append({"key": line["key"], "error": {"code": 13, "message": "internal"}}
                       if text is None else {"key": line["key"], "response": reply(text)})
        return "".join(json.dumps(o) + "\n" for o in out).encode()


def test_gemini_batch_rows_match_requests_and_resume(tmp_path, monkeypatch):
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
    stub = StubGemini({"r0": "**Rating: 5**", "r1": "2"})
    monkeypatch.setattr(gemini.GeminiVLMScorer, "_get_client", lambda self: stub)
    out = tmp_path / "out"
    argv = ["x", "--model", MODEL, "--prompt", "zero_shot", "--data", str(pool),
            "--out", str(out), "--tag", "t", "--max-mb", "0.0001"]
    monkeypatch.setattr(sys, "argv", argv)
    assert score_api_batch.main() == 0

    assert len(stub.jobs) == 3  # the tiny size cap forces one request per job
    assert all(model == MODEL for model, _ in stub.jobs.values())
    line = stub.inputs["files/in0"][0]
    assert line["key"] == "r0"
    assert line["request"]["generation_config"]["thinking_config"] == {"thinking_level": "medium"}
    assert not list(out.glob("batch_input_*"))  # input files are removed once submitted
    rows = json.loads((out / "scores_gemini_robotics_er_2_preview_zs__libero_goal.json").read_text())
    assert [r["traj_id"] for r in rows] == [r["traj_id"] for r in index]
    assert rows[0]["score"] == 1.0 and rows[1]["score"] == 0.25
    assert rows[0]["usage"] == {"input_tokens": 9000, "output_tokens": 503, "thought_tokens": 500}
    assert rows[0]["finish_reason"] == "STOP"
    assert np.isnan(rows[2]["score"]) and "internal" in rows[2]["error"]
    state = json.loads((out / "batch_state_t.json").read_text())
    assert state["batches"] == ["batches/b0", "batches/b1", "batches/b2"]
    assert state["files"] == ["files/in0", "files/in1", "files/in2"]
    assert state["thinking_level"] == "medium"

    # --resume collects the same jobs again without creating any.
    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    assert score_api_batch.main() == 0
    assert len(stub.jobs) == 3 and stub.downloads == 6
    assert json.loads((out / "scores_gemini_robotics_er_2_preview_zs__libero_goal.json")
                      .read_text())[:2] == rows[:2]
