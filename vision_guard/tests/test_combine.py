"""Text + head join and head-only scoring (combine_filter.py, infer_filter_head.py)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import read_jsonl, touch, write_jsonl


@pytest.fixture
def clip_tree(tmp_path):
    clips = tmp_path / "clips-10s-02-12"
    for rel in ("camera28/a.mp4", "camera30/b.mp4", "camera30/c.mp4"):
        touch(clips / rel)
    listing = clips / "filter.txt"
    listing.write_text("# header\ncamera28/a.mp4\n\ncamera30/b.mp4\ncamera30/c.mp4\n", encoding="utf-8")
    return clips, listing


def test_clip_list(impl, clip_tree, tmp_path):
    clips, listing = clip_tree
    rows = impl.clip_list(listing, clips)
    assert rows == [
        ("camera28/a.mp4", "camera28", (clips / "camera28/a.mp4").resolve()),
        ("camera30/b.mp4", "camera30", (clips / "camera30/b.mp4").resolve()),
        ("camera30/c.mp4", "camera30", (clips / "camera30/c.mp4").resolve()),
    ]
    listing.write_text("camera28/a.mp4\ncamera28/a.mp4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate in"):
        impl.clip_list(listing, clips)
    listing.write_text("camera28/zz.mp4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing video"):
        impl.clip_list(listing, clips)
    listing.write_text("# none\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no videos in"):
        impl.clip_list(listing, clips)


def test_combine_score_text_phantom_adds_punches_and_resumes(impl, vllm, clip_tree, tmp_path):
    clips, listing = clip_tree
    rows = impl.clip_list(listing, clips)
    out = tmp_path / "infer" / "text.jsonl"
    write_jsonl(out, [{"file": "camera28/a.mp4", "predicted": False, "error": None}, {"file": "camera30/b.mp4", "error": "HTTP 500"}])
    vllm.reply = lambda payload: '{"punches": [{"enter": false, "t": 3, "gap": "left_gap"}], "violation": true}'
    impl.combine_score_text(rows, out, "SYS", "phantom-punching-v11", vllm.base_url)
    assert len(vllm.requests) == 2
    assert vllm.requests[0]["max_tokens"] == 1024 and vllm.requests[0]["messages"][0]["content"] == "SYS"
    new = read_jsonl(out)[2:]
    assert new[0] == {
        "file": "camera30/b.mp4",
        "camera": "camera30",
        "raw": vllm.reply(None),
        "predicted": True,
        "error": None,
        "punches": "PHANTOM 3s left_gap",
    }

    out2 = tmp_path / "tail" / "text.jsonl"
    impl.combine_score_text(rows[:1], out2, "SYS", "tailgate-v8", vllm.base_url)
    assert "punches" not in read_jsonl(out2)[0]

    vllm.status = 500
    out3 = tmp_path / "err" / "text.jsonl"
    impl.combine_score_text(rows[:1], out3, "SYS", "phantom-punching-v11", vllm.base_url)
    row = read_jsonl(out3)[0]
    assert row["predicted"] is None and row["punches"] is None and row["error"].startswith("HTTP 500")


def test_head_or_text(impl):
    assert impl.head_or_text(True, 0.0) is True
    assert impl.head_or_text(False, 0.5) is True
    assert impl.head_or_text(False, 0.49) is False


def test_link_positives_replaces_old_links(impl, clip_tree, tmp_path):
    clips, _ = clip_tree
    positive = tmp_path / "positive"
    (positive / "old").mkdir(parents=True)
    (positive / "old" / "x.mp4").symlink_to(clips / "camera28/a.mp4")
    keep = touch(positive / "scores.jsonl", b"keep")
    impl.link_positives([{"file": "camera30/b.mp4", "violation": True}, {"file": "camera30/c.mp4", "violation": False}], clips, positive)
    links = sorted(p.relative_to(positive).as_posix() for p in positive.rglob("*") if p.is_symlink())
    assert links == ["camera30/b.mp4"]
    assert (positive / "camera30/b.mp4").resolve() == (clips / "camera30/b.mp4").resolve()
    assert keep.read_bytes() == b"keep"


def _head(path):
    np.savez(path, mean=np.zeros(2), std=np.ones(2), weight=np.array([4.0, 0.0]), bias=np.array(0.0))
    return path


@pytest.mark.parametrize("task", ["phantom", "tailgate"])
def test_join(impl, clip_tree, tmp_path, task):
    clips, listing = clip_tree
    rows = impl.clip_list(listing, clips)
    out = tmp_path / "infer"
    text = [
        {"file": "camera28/a.mp4", "predicted": True, "punches": "PHANTOM 1s left_gap"},
        {"file": "camera30/b.mp4", "predicted": False},
        {"file": "camera30/c.mp4", "predicted": False},
    ]
    write_jsonl(out / "text.jsonl", text)
    vectors = {"camera28/a.mp4": np.array([-1.0, 0]), "camera30/b.mp4": np.array([1.0, 0]), "camera30/c.mp4": np.array([-2.0, 0])}
    impl.save_vectors(out / "embeddings.npz", list(vectors), vectors, "CFG")
    positive = tmp_path / "positive"
    impl.join(task, rows, out, clips, positive, _head(tmp_path / "head.npz"))

    scores = read_jsonl(positive / "scores.jsonl")
    assert [row["file"] for row in scores] == ["camera30/b.mp4", "camera28/a.mp4", "camera30/c.mp4"]
    first = scores[0]
    assert first["camera"] == "camera30" and first["text"] is False and first["head"] is True and first["violation"] is True
    assert first["prob"] == round(1 / (1 + np.exp(-4.0)), 6)
    if task == "phantom":
        assert scores[1]["punches"] == "PHANTOM 1s left_gap" and scores[0]["punches"] == ""
    else:
        assert "punches" not in scores[0]
    summary = json.loads((out / "summary.json").read_text())
    assert summary == {
        "clips": 3,
        "positive": 2,
        "head_positive": 1,
        "rule": "head overrides only when score >= 0.5; otherwise keep text",
        "positive_dir": str(positive.resolve()),
        "text_violation": 1,
        "head_and_text_both_true": 0,
        "head_true_text_false": 1,
        "head_false_text_true": 1,
    }
    assert sorted(p.relative_to(positive).as_posix() for p in positive.rglob("*.mp4")) == ["camera28/a.mp4", "camera30/b.mp4"]


def test_join_needs_complete_inputs(impl, clip_tree, tmp_path):
    clips, listing = clip_tree
    rows = impl.clip_list(listing, clips)
    out = tmp_path / "infer"
    write_jsonl(out / "text.jsonl", [{"file": "camera28/a.mp4", "predicted": True}])
    impl.save_vectors(out / "embeddings.npz", ["camera28/a.mp4"], {"camera28/a.mp4": np.zeros(2)}, "CFG")
    with pytest.raises(ValueError, match="incomplete phantom join: text 2, vectors 2"):
        impl.join("phantom", rows, out, clips, tmp_path / "pos", _head(tmp_path / "head.npz"))


def test_infer_filter_head_scores_cached_vectors(impl, clip_tree, tmp_path):
    clips, listing = clip_tree
    adapter = tmp_path / "lora"
    adapter.mkdir()
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("SYS\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    config = impl.embed_config("base", str(adapter.resolve()), -1, "SYS")
    vectors = {"camera28/a.mp4": np.array([1.0, 0]), "camera30/b.mp4": np.array([-1.0, 0]), "camera30/c.mp4": np.array([0.5, 0])}
    impl.save_vectors(out / "embeddings.npz", list(vectors), vectors, config)
    head = _head(tmp_path / "head.npz")
    positive = tmp_path / "positive"
    args = ["--list", str(listing), "--clips", str(clips), "--adapter", str(adapter), "--prompt", str(prompt),
            "--head", str(head), "--out-dir", str(out), "--positive-dir", str(positive), "--model", "base"]
    assert impl.infer_filter_head(args) == 0
    scores = read_jsonl(positive / "scores.jsonl")
    assert [(row["file"], row["violation"]) for row in scores] == [
        ("camera28/a.mp4", True),
        ("camera30/c.mp4", True),
        ("camera30/b.mp4", False),
    ]
    assert scores[0]["prob"] == round(float(1 / (1 + np.exp(-4.0))), 6)
    summary = json.loads((out / "summary.json").read_text())
    assert summary == {
        "clips": 3,
        "threshold": 0.5,
        "positive": 2,
        "prob_max": scores[0]["prob"],
        "prob_max_file": "camera28/a.mp4",
        "adapter": str(adapter.resolve()),
        "prompt": str(prompt.resolve()),
        "head": str(head.resolve()),
        "embeddings": str(out / "embeddings.npz"),
        "positive_dir": str(positive.resolve()),
    }
    assert sorted(p.relative_to(positive).as_posix() for p in positive.rglob("*.mp4")) == ["camera28/a.mp4", "camera30/c.mp4"]
