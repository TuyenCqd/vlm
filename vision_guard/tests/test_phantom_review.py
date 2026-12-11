"""Pre-labelling phantom review clips with llm_test (trainning/build_phantom_review.py)."""

from __future__ import annotations

import base64
import random

import pytest

from conftest import PROMPTS, touch, write_jsonl


def test_positive_prompt_flips_the_shipped_negative_prompt(impl):
    negative = (PROMPTS / "negative_promt.txt").read_text(encoding="utf-8").strip()
    positive = impl.positive_prompt_from(negative)
    assert "This clip is confirmed phantom punching." in positive
    assert '"violation": true' in positive and '"violation": false' not in positive
    assert positive.strip() == (PROMPTS / "positive_promt.txt").read_text(encoding="utf-8").strip()
    with pytest.raises(ValueError, match="negative prompt has no sentence to flip"):
        impl.positive_prompt_from("unrelated")


def test_positives_and_negatives(impl, tmp_path):
    cam = tmp_path / "camera30"
    for name in ("2026-12-02_a.mp4", "2026-12-02_b.mp4", "2026-12-02_n1.mp4", "2026-12-02_n2.mp4", "2026-12-02_n3.mp4"):
        touch(cam / name)
    manual = write_jsonl(
        tmp_path / "manual.jsonl",
        [
            {"file": "2026-12-02_b.mp4", "parsed": {"violation_type": "both"}},
            {"file": "2026-12-02_a.mp4", "parsed": {"violation_type": "phantom_punching"}},
            {"file": "2026-12-02_n1.mp4", "parsed": {"violation_type": "tailgating"}},
            {"file": "2026-11-11_old.mp4", "parsed": {"violation_type": "phantom_punching"}},
        ],
    )
    assert impl.review_positives(manual, cam) == [cam / "2026-12-02_a.mp4", cam / "2026-12-02_b.mp4"]

    filt = tmp_path / "filter.txt"
    filt.write_text(
        "camera30/2026-12-02_a.mp4\ncamera30/2026-12-02_n1.mp4\n2026-12-02_n2.mp4\n\ncamera30/2026-12-02_n3.mp4\ncamera30/gone.mp4\n",
        encoding="utf-8",
    )
    names = impl.review_filter_names(filt)
    assert names == {"2026-12-02_a.mp4", "2026-12-02_n1.mp4", "2026-12-02_n2.mp4", "2026-12-02_n3.mp4", "gone.mp4"}
    picked = impl.review_negatives({"2026-12-02_a.mp4"}, 2, 3407, filt, cam)
    pool = [cam / n for n in ("2026-12-02_n1.mp4", "2026-12-02_n2.mp4", "2026-12-02_n3.mp4")]
    assert picked == random.Random(3407).sample(pool, 2)
    with pytest.raises(ValueError, match="need 9 negatives in the filter, pool has 3"):
        impl.review_negatives({"2026-12-02_a.mp4"}, 9, 0, filt, cam)


def test_positives_errors(impl, tmp_path):
    manual = write_jsonl(tmp_path / "m.jsonl", [{"file": "2026-12-02_x.mp4", "parsed": {"violation_type": "both"}}])
    with pytest.raises(ValueError, match="missing positive clip"):
        impl.review_positives(manual, tmp_path)
    with pytest.raises(ValueError, match="no 2/12 phantom positives in"):
        impl.review_positives(tmp_path / "none.jsonl", tmp_path)
    empty = tmp_path / "f.txt"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty filter"):
        impl.review_filter_names(empty)


def test_label_one_sends_base64_video_and_cleans_answer(impl, vllm, tmp_path):
    video = touch(tmp_path / "camera30" / "clip.mp4", b"\x00\x01video")
    vllm.reply = lambda payload: '```json\n{"punches": [{"person": 1, "t": 2, "gap": "left_gap", "enter": false}], "violation": false}\n```'
    row = impl.label_one(video, "PROMPT", "negative_promt.txt", True, 5, 0, vllm.base_url, "llm_test")
    assert row == {
        "label": "pos",
        "file": "clip.mp4",
        "video": "camera30",
        "camera": "camera30",
        "path": str(video.resolve()),
        "model": "llm_test",
        "base_url": vllm.base_url,
        "prompt_file": "negative_promt.txt",
        "source": "camera30",
        "parsed": {"punches": [{"person": 1, "t": 2.0, "gap": "left_gap", "enter": False}], "violation": True},
        "raw": vllm.reply(None),
        "error": None,
        "review": "unreview",
    }
    payload = vllm.requests[0]
    assert payload["model"] == "llm_test" and payload["temperature"] == 0 and payload["max_tokens"] == 512
    assert payload["messages"][0] == {"role": "system", "content": "PROMPT"}
    url = payload["messages"][1]["content"][0]["video_url"]["url"]
    assert url == "data:video/mp4;base64," + base64.b64encode(b"\x00\x01video").decode()


def test_label_one_retries_then_reports_error(impl, vllm, tmp_path):
    video = touch(tmp_path / "cam" / "clip.mp4")
    vllm.status = 500
    row = impl.label_one(video, "P", "p.txt", False, 5, 2, vllm.base_url, "m")
    assert len(vllm.requests) == 3
    assert row["label"] == "neg" and row["raw"] == "" and row["parsed"] == {"punches": [], "violation": False}
    assert row["error"].startswith("HTTP 500")
    vllm.status = 200
    vllm.reply = lambda payload: "   "
    row = impl.label_one(video, "P", "p.txt", False, 5, 0, vllm.base_url, "m")
    assert row["error"] == "empty completion"
