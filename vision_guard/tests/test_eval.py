"""Scoring against a vLLM server (trainning/eval_phantom.py, eval_tailgate_v8.py)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import read_jsonl, touch, write_jsonl


def _eval_row(video, truth, file=None):
    row = {
        "messages": [
            {"role": "system", "content": " SYSTEM "},
            {"role": "user", "content": "<video>"},
            {"role": "assistant", "content": "{}"},
        ],
        "videos": [str(video)],
        "truth": truth,
    }
    if file:
        row["file"] = file
    return row


def test_score_row_builds_request_and_scores(impl, vllm, tmp_path):
    video = touch(tmp_path / "a.mp4")
    vllm.reply = lambda payload: '{"punches": [], "violation": true}'
    result = impl.score_row(_eval_row(video, True), vllm.base_url, "phantom-v11", 5, 64)
    assert result == {
        "file": "a.mp4",
        "video": str(video),
        "truth": True,
        "raw": '{"punches": [], "violation": true}',
        "predicted": True,
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        "correct": True,
    }
    assert vllm.requests[0] == {
        "model": "phantom-v11",
        "temperature": 0,
        "max_tokens": 64,
        "messages": [
            {"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": [{"type": "video_url", "video_url": {"url": video.resolve().as_uri()}}]},
        ],
    }
    vllm.reply = lambda payload: "not json"
    result = impl.score_row(_eval_row(video, False, file="named.mp4"), vllm.base_url, "m", 5, 64)
    assert result["file"] == "named.mp4" and result["error"] == "no json object" and result["correct"] is False


@pytest.mark.parametrize(
    "row, message",
    [
        ({"videos": ["a", "b"]}, "expected one video path"),
        ({"videos": ["/nope.mp4"]}, "video not found"),
        ({"videos": ["VIDEO"], "truth": "x"}, "truth must be a boolean"),
        ({"videos": ["VIDEO"], "truth": True, "messages": []}, "missing system turn"),
    ],
)
def test_score_row_rejects_bad_rows(impl, tmp_path, row, message):
    video = touch(tmp_path / "a.mp4")
    row = json.loads(json.dumps(row).replace("VIDEO", str(video)))
    with pytest.raises(ValueError, match=message):
        impl.score_row(row, "http://127.0.0.1:9/v1", "m", 1, 1)


def test_score_row_request_error_is_recorded(impl, vllm, tmp_path):
    video = touch(tmp_path / "a.mp4")
    vllm.status = 503
    result = impl.score_row(_eval_row(video, True), vllm.base_url, "m", 5, 8)
    assert result["correct"] is False and result["error"].startswith("HTTP 503")


def test_evaluate_summary(impl, vllm, tmp_path):
    clips = [touch(tmp_path / f"{name}.mp4") for name in ("p1", "p2", "n1", "n2")]
    answers = {"p1": '{"violation": true}', "p2": '{"violation": false}', "n1": '{"violation": false}', "n2": "oops"}

    def reply(payload):
        url = payload["messages"][1]["content"][0]["video_url"]["url"]
        return answers[url.rsplit("/", 1)[-1].removesuffix(".mp4")]

    vllm.reply = reply
    data = write_jsonl(
        tmp_path / "eval.jsonl",
        [_eval_row(clips[0], True), _eval_row(clips[1], True), _eval_row(clips[2], False), _eval_row(clips[3], False)],
    )
    summary, rows = impl.evaluate_phantom(data, vllm.base_url, "m", 5, 32)
    assert summary == {
        "rows": 4,
        "correct": 2,
        "accuracy": 0.5,
        "positive_correct": 1,
        "positive": 2,
        "positive_accuracy": 0.5,
        "negative_correct": 1,
        "negative": 2,
        "negative_accuracy": 0.5,
        "parse_or_request_fail": 1,
        "data": str(data),
        "base_url": vllm.base_url,
        "model": "m",
    }
    assert [row["correct"] for row in rows] == [True, False, True, False]


def test_evaluate_stops_on_request_failure(impl, vllm, tmp_path):
    video = touch(tmp_path / "a.mp4")
    data = write_jsonl(tmp_path / "eval.jsonl", [_eval_row(video, True)])
    vllm.status = 500
    with pytest.raises(RuntimeError, match="HTTP 500"):
        impl.evaluate_phantom(data, vllm.base_url, "m", 5, 8)
    with pytest.raises(ValueError, match="missing"):
        impl.evaluate_phantom(tmp_path / "none.jsonl", vllm.base_url, "m", 5, 8)


# --- tailgate ---
@pytest.fixture
def tailgate_tree(tmp_path):
    positives = tmp_path / "positives-10s"
    clips = tmp_path / "clips-10s"
    day12 = tmp_path / "clips-10s-12-11"
    touch(positives / "tail_1.mp4")
    touch(positives / "tail_2.mp4")
    touch(clips / "camera28" / "d11a.mp4")
    touch(clips / "camera30" / "d11b.mp4")
    touch(day12 / "camera30" / "d12a.mp4")
    filt = tmp_path / "tailgating-filter.txt"
    filt.write_text("camera28/d11a.mp4\n\ncamera30/d11b.mp4\n", encoding="utf-8")
    return positives, filt, clips, day12


def test_tailgate_rows(impl, tailgate_tree):
    positives, filt, clips, day12 = tailgate_tree
    rows = impl.tailgate_rows(positives, filt, clips, day12)
    assert rows == [
        {"file": "tail_1.mp4", "video": str((positives / "tail_1.mp4").resolve()), "truth": True, "group": "positive"},
        {"file": "tail_2.mp4", "video": str((positives / "tail_2.mp4").resolve()), "truth": True, "group": "positive"},
        {"file": "d11a.mp4", "video": str((clips / "camera28" / "d11a.mp4").resolve()), "truth": False, "group": "day11"},
        {"file": "d11b.mp4", "video": str((clips / "camera30" / "d11b.mp4").resolve()), "truth": False, "group": "day11"},
        {
            "file": "d12a.mp4",
            "video": str((day12 / "camera30" / "d12a.mp4").resolve()),
            "truth": False,
            "group": "day12",
            "camera": "camera30",
        },
    ]
    touch(day12 / "camera28" / "tail_1.mp4")
    with pytest.raises(ValueError, match="clip filenames are not unique"):
        impl.tailgate_rows(positives, filt, clips, day12)


def test_tailgate_rows_missing_video(impl, tailgate_tree):
    positives, filt, clips, day12 = tailgate_tree
    filt.write_text("camera28/gone.mp4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="1 videos missing"):
        impl.tailgate_rows(positives, filt, clips, day12)


def test_needs_text_and_text_counts(impl):
    assert impl.needs_text(None) is True
    assert impl.needs_text({"error": "HTTP 500: x"}) is True
    assert impl.needs_text({"error": "request failed: x"}) is True
    assert impl.needs_text({"error": "no json object"}) is False
    assert impl.needs_text({"predicted": True}) is False
    truth = {"a": True, "b": False, "c": False, "d": True}
    text = {"a": {"predicted": True}, "b": {"predicted": True}, "c": {"error": "x", "predicted": False}}
    assert impl.text_counts(["a", "b", "c", "d"], truth, text) == {"correct": "1/4", "parse_or_request_fail": 2}


def test_tailgate_score_text_resumes(impl, vllm, tailgate_tree, tmp_path):
    rows = impl.tailgate_rows(*tailgate_tree)
    prompt = tmp_path / "tailgating-system.txt"
    prompt.write_text("TAIL PROMPT\n", encoding="utf-8")
    out = tmp_path / "out" / "text.jsonl"
    write_jsonl(
        out,
        [
            {"file": "tail_1.mp4", "predicted": True, "error": None},
            {"file": "tail_2.mp4", "predicted": None, "error": "HTTP 500: x"},
        ],
    )
    vllm.reply = lambda payload: '{"passes": [], "violation": false}'
    impl.tailgate_score_text(rows, out, vllm.base_url, "tailgate-v8", 2, 5, prompt)
    assert len(vllm.requests) == 4
    assert {req["messages"][0]["content"] for req in vllm.requests} == {"TAIL PROMPT"}
    written = read_jsonl(out)[2:]
    by_file = {row["file"]: row for row in written}
    assert set(by_file) == {"tail_2.mp4", "d11a.mp4", "d11b.mp4", "d12a.mp4"}
    assert by_file["d12a.mp4"] == {
        "file": "d12a.mp4",
        "group": "day12",
        "truth": False,
        "video": rows[4]["video"],
        "camera": "camera30",
        "raw": '{"passes": [], "violation": false}',
        "predicted": False,
        "error": None,
        "finish_reason": "stop",
    }


def test_tailgate_fit_head(impl, tmp_path):
    rng = np.random.default_rng(1)
    rows, vectors = [], {}
    for i in range(12):
        rows.append({"file": f"p{i}.mp4", "video": "", "truth": True, "group": "positive"})
        vectors[f"p{i}.mp4"] = rng.normal(2.0, 1.0, 6)
    for i in range(240):
        rows.append({"file": f"n{i}.mp4", "video": "", "truth": False, "group": "day11"})
        vectors[f"n{i}.mp4"] = rng.normal(-2.0, 1.0, 6)
    for i in range(20):
        rows.append({"file": f"d{i}.mp4", "video": "", "truth": False, "group": "day12", "camera": "camera30"})
        vectors[f"d{i}.mp4"] = rng.normal(-2.0, 1.0, 6)
    out = tmp_path / "tailgate-v8"
    out.mkdir()
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("P\n", encoding="utf-8")
    adapter = tmp_path / "lora"
    config = impl.tailgate_config("base-model", adapter, "P")
    assert json.loads(config) == {"model": "base-model", "adapter": str(adapter), "layer": -1, "prompt": "P"}
    names = [row["file"] for row in rows]
    impl.save_vectors(out / "embeddings.npz", names[:200], vectors, config)
    impl.save_vectors(out / "embeddings-s1.npz", names[200:], vectors, config)
    write_jsonl(out / "text.jsonl", [{"file": "p0.mp4", "predicted": True}, {"file": "n0.mp4", "predicted": True}])

    impl.tailgate_fit_head(rows, out, prompt, "base-model", adapter)

    summary = json.loads((out / "summary.json").read_text())
    assert summary["train_clips"] == {"positive": 4, "negative": 40}
    assert summary["test_clips"] == {"positive": 8, "negative": 200}
    assert summary["train"] == {"positive": "4/4", "negative": "40/40", "false_positive": 0, "false_negative": 0}
    assert summary["test"]["positive"] == "8/8" and summary["test"]["negative"] == "200/200"
    assert summary["text"]["positive"] == {"correct": "1/12", "parse_or_request_fail": 11}
    assert summary["text"]["day11"] == {"correct": "0/240", "parse_or_request_fail": 239}
    assert summary["head_day12"]["negative"] == "20/20"
    assert len(summary["day12_top"]) == 15 and summary["day12_max_prob"] == summary["day12_top"][0]
    assert summary["adapter"] == str(adapter) and summary["prompt"] == str(prompt)
    split = json.loads((out / "split.json").read_text())
    assert sorted(split) == ["test_neg", "test_pos", "train_neg", "train_pos"]
    head = np.load(out / "head.npz")
    assert sorted(head.files) == ["bias", "mean", "std", "weight"] and head["weight"].shape == (6,)


def test_tailgate_fit_head_needs_every_vector(impl, tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    prompt = tmp_path / "p.txt"
    prompt.write_text("P", encoding="utf-8")
    rows = [{"file": "a.mp4", "video": "", "truth": True, "group": "positive"}]
    with pytest.raises(ValueError, match="1 clips have no embedding, first a.mp4"):
        impl.tailgate_fit_head(rows, out, prompt, "m", tmp_path)
