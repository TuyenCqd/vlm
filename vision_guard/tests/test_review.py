"""Review UI logic without the browser (trainning/review.py)."""

from __future__ import annotations

import json

import pytest

from conftest import read_jsonl, touch, write_jsonl


@pytest.mark.parametrize(
    "value, stored",
    [("", "unreview"), ("Pending", "unreview"), ("chưa review", "unreview"), ("KEEP", "keep"), ("giữ", "keep"),
     ("remove", "drop"), ("bỏ", "drop"), ("other", "unreview")],
)
def test_normalize_review(impl, value, stored):
    assert impl.normalize_review(value) == stored


def test_review_labels(impl):
    assert impl.review_ui("keep") == "giữ" and impl.review_ui("drop") == "bỏ" and impl.review_ui("x") == "chưa review"
    assert impl.file_review_value("keep") == "keep"
    assert impl.file_review_value("drop") == "remove"
    assert impl.file_review_value("unreview") == "unreview"


@pytest.mark.parametrize(
    "answer, expected",
    [({"is_violation": "Yes"}, True), ({"is_violation": "no"}, False), ({"is_violation": "?"}, None),
     ({"violation": True}, True), ({"violation": "no"}, False), ({"violation": "maybe"}, None), ({}, None)],
)
def test_violation_of(impl, answer, expected):
    assert impl.violation_of(answer) is expected


def test_answer_of_and_parse_answer_text(impl):
    assert impl.answer_of({"parsed": {"violation": True}}) == {"violation": True}
    assert impl.answer_of({"parsed": {}, "raw": 'x {"punches": []} y'}) == {"punches": []}
    flat = {"file": "a", "violation": False}
    assert impl.answer_of(flat) is flat
    assert impl.answer_of({"file": "a"}) == {}
    assert impl.parse_answer_text('```json\n{"a": 1}\n```') == {"a": 1}
    assert impl.parse_answer_text("[1]") is None
    assert impl.parse_answer_text("{bad}") is None


def test_display_answer_prefers_task_field(impl):
    answer = {"punches": [{"t": 1}], "passes": [], "violation": True, "violation_type": "both", "evidence": "e"}
    assert json.loads(impl.display_answer(answer, "phantom")) == {"punches": [{"t": 1}], "violation": True, "violation_type": "both"}
    assert json.loads(impl.display_answer(answer, "tailgate")) == {"passes": [], "violation": True, "violation_type": "both"}
    assert impl.display_answer({"evidence": "seen"}, "phantom") == "seen"


def test_clip_location(impl, tmp_path):
    clips = tmp_path / "clips-10s-02-12"
    direct = touch(tmp_path / "direct.mp4")
    assert impl.clip_location({"file": "x.mp4", "path": str(direct)}, clips) == ("x.mp4", str(direct.resolve()))
    in_cam = touch(clips / "camera28" / "c.mp4")
    assert impl.clip_location({"file": "c.mp4"}, clips) == ("c.mp4", str(in_cam.resolve()))
    other = touch(clips / "camera99" / "d.mp4")
    assert impl.clip_location({"file": "d.mp4"}, clips) == ("d.mp4", str(other.resolve()))
    name, path = impl.clip_location({"file": "gone.mp4"}, clips)
    assert name == "gone.mp4" and path.endswith("gone.mp4")


def _model_rows(clips):
    return [
        {"file": "a.mp4", "camera": "camera30", "label": "pos", "model": "llm_test", "review": "keep",
         "parsed": {"punches": [{"t": 1}], "violation": True}, "raw": "{}"},
        {"file": "b.mp4", "camera": "camera30", "label": "neg", "model": "llm_test", "review": "unreview",
         "parsed": {"punches": [], "violation": False}, "raw": "{}", "note": "n"},
        {"file": "c.mp4", "camera": "camera30", "review": "remove", "raw": '{"punches": [], "violation": false}'},
    ]


def test_llm_from_rows(impl, tmp_path):
    clips = tmp_path / "clips"
    touch(clips / "camera30" / "a.mp4")
    samples = impl.llm_from_rows(_model_rows(clips), "phantom", "llm", clips)
    assert [s["id"] for s in samples] == ["llm:camera30:a.mp4", "llm:camera30:b.mp4", "llm:camera30:c.mp4"]
    first = samples[0]
    assert first["role"] == "phantom" and first["violation"] is True and first["review"] == "keep"
    assert first["video"] == str((clips / "camera30" / "a.mp4").resolve())
    assert first["pick_reason"] == "llm_test" and first["normal_type"] == "unsure"
    assert json.loads(first["evidence"]) == {"punches": [{"t": 1}], "violation": True}
    assert samples[1]["role"] == "" and samples[1]["note"] == "n" and samples[2]["review"] == "drop"
    tail = impl.llm_from_rows(_model_rows(clips)[:1], "tailgate", "x", clips)
    assert tail[0]["role"] == "tailgating" and tail[0]["id"] == "x:camera30:a.mp4"


def test_visible_and_move(impl):
    samples = [
        {"review": "keep", "role": "phantom", "violation": True},
        {"review": "unreview", "role": "", "violation": False},
        {"review": "drop", "role": "", "violation": False},
        {"review": "unreview", "role": "phantom", "violation": True},
    ]
    f = impl.FILTERS
    assert impl.visible_indices(samples, f["all"], "phantom") == [0, 1, 2, 3]
    assert impl.visible_indices(samples, f["pending"], "phantom") == [1, 3]
    assert impl.visible_indices(samples, f["keep"], "phantom") == [0]
    assert impl.visible_indices(samples, f["drop"], "phantom") == [2]
    assert impl.visible_indices(samples, f["normal"], "phantom") == [1, 2]
    assert impl.visible_indices(samples, impl.role_filter("phantom"), "phantom") == [0, 3]
    assert impl.move_index(samples, 1, f["pending"], 1, "phantom") == 3
    assert impl.move_index(samples, 3, f["pending"], 1, "phantom") == 3
    assert impl.move_index(samples, 0, f["pending"], 1, "phantom") == 1
    assert impl.move_index(samples, 2, f["pending"], -1, "phantom") == 1
    assert impl.move_index(samples, 0, f["drop"], -1, "phantom") == 2
    assert impl.move_index([], 0, f["all"], 1, "phantom") == -1


def test_write_evidence(impl):
    row = {"parsed": {"punches": [], "passes": [1], "violation": False}, "raw": "{}"}
    impl.write_evidence(row, '{"punches": [{"t": 2}], "violation": true, "violation_type": "phantom_punching"}', "phantom")
    assert row["parsed"] == {"punches": [{"t": 2}], "violation": True, "violation_type": "phantom_punching"}
    assert json.loads(row["raw"]) == row["parsed"]

    tail = {"parsed": {"passes": [], "violation": False}}
    impl.write_evidence(tail, '{"punches": [{"t": 1}]}', "tailgate")
    assert tail["parsed"] == {"passes": [], "violation": False, "punches": [{"t": 1}]}

    free = {"parsed": {"violation": False}, "raw": '{"violation": false}'}
    impl.write_evidence(free, "just words", "phantom")
    assert free["parsed"]["evidence"] == "just words" and json.loads(free["raw"])["evidence"] == "just words"
    bare = {"evidence": "old"}
    impl.write_evidence(bare, "new", "phantom")
    assert bare == {"evidence": "new"}


def test_samples_from_file_and_write_back(impl, tmp_path):
    clips = tmp_path / "clips"
    touch(clips / "camera30" / "a.mp4")
    source = write_jsonl(tmp_path / "review-phantom-punching.jsonl", _model_rows(clips))
    samples = impl.samples_from_file(source, "phantom", source, clips)
    assert [s["id"] for s in samples][0] == "llm:camera30:a.mp4"
    assert {s["source_path"] for s in samples} == {str(source.resolve())}
    other = impl.samples_from_file(source, "phantom", tmp_path / "default.jsonl", clips)
    assert other[0]["id"] == "review-phantom-punching:camera30:a.mp4"

    samples[1]["review"] = "keep"
    samples[1]["evidence"] = '{"punches": [{"t": 4}], "violation": true}'
    assert impl.write_source_reviews(samples, "phantom") == [source.name]
    rows = read_jsonl(source)
    assert rows[1]["review"] == "keep"
    assert rows[1]["parsed"] == {"punches": [{"t": 4}], "violation": True}
    assert rows[2]["review"] == "remove"
    assert impl.write_source_reviews(impl.samples_from_file(source, "phantom", source, clips), "phantom") == []

    plain = write_jsonl(tmp_path / "plain.jsonl", [{"id": "s1", "video": str(clips / "camera30" / "a.mp4"), "review": "keep"},
                                                    {"id": "s1"}, {"video": "x"}])
    loaded = impl.samples_from_file(plain, "phantom", source, clips)
    assert len(loaded) == 1 and loaded[0]["id"] == "s1" and loaded[0]["review"] == "keep"
    assert loaded[0]["source_name"] == "s1" and loaded[0]["normal_type"] == "unsure"
