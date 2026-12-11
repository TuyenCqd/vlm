"""Parsing model replies into violation flags and punch lists."""

from __future__ import annotations

import urllib.request

import pytest


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"violation": true}', (True, None)),
        ('```json\n{"punches": [], "violation": false}\n```', (False, None)),
        ('note {"violation": false} tail', (False, None)),
        ("no braces", (None, "no json object")),
        ('{"violation": "yes"}', (None, "missing boolean violation")),
        ("[1]", (None, "no json object")),
    ],
)
def test_parse_violation(impl, text, expected):
    assert impl.parse_violation(text) == expected


def test_parse_violation_invalid_json(impl):
    flag, error = impl.parse_violation("{bad}")
    assert flag is None and error.startswith("invalid json (")


@pytest.mark.parametrize(
    "text, expected",
    [
        ('```\n{"a": 1}\n```', ({"a": 1}, None)),
        ('x {"a": 1} y', ({"a": 1}, None)),
        ("{}", ({}, None)),
        ("}{", (None, "no json object")),
    ],
)
def test_parse_answer(impl, text, expected):
    assert impl.parse_answer(text) == expected


@pytest.mark.parametrize(
    "answer, flag",
    [('{"violation": true}', "true"), ('{"violation":false}', "false"), ('{"violation": null}', "other")],
)
def test_violation_flag(impl, answer, flag):
    assert impl.violation_flag(answer) == flag


def test_answer_truth(impl):
    assert impl.answer_truth('{"violation": true}', "w") is True
    with pytest.raises(ValueError, match="w: assistant answer has no JSON object"):
        impl.answer_truth("none", "w")
    with pytest.raises(ValueError, match="w: assistant answer is not JSON"):
        impl.answer_truth("{x}", "w")
    with pytest.raises(ValueError, match="w: assistant answer has no boolean violation"):
        impl.answer_truth('{"violation": 1}', "w")


def test_extract_json_and_punch_summary(impl):
    assert impl.extract_json('a {"x": 1} b') == {"x": 1}
    assert impl.extract_json("{oops}") is None
    assert impl.extract_json("plain") is None
    assert impl.punches_summary(None) == "unparsed"
    assert impl.punches_summary({"punches": []}) == "no punch"
    reply = {"punches": [{"enter": True, "t": 1.5, "gap": "left_gap"}, {"enter": False, "t": 6, "gap": "right_gap"}]}
    assert impl.punches_summary(reply) == "in 1.5s left_gap, PHANTOM 6s right_gap"


@pytest.mark.parametrize("value, expected", [(True, True), ("Yes", True), ("no", False), ("maybe", None), (0, None)])
def test_as_bool(impl, value, expected):
    assert impl.as_bool(value) is expected


def test_clean_answer_keeps_valid_punches_and_forces_violation(impl):
    parsed = {
        "punches": [
            {"person": "1", "t": "6.5", "gap": "right_gap", "enter": "false"},
            {"person": 2, "t": 1, "gap": "center", "enter": True},
            {"person": "x", "t": 1, "gap": "left_gap", "enter": True},
            {"person": 3, "t": 2, "gap": "left_gap", "enter": "maybe"},
            "junk",
        ],
        "violation": False,
    }
    assert impl.clean_answer(parsed, True) == {
        "punches": [{"person": 1, "t": 6.5, "gap": "right_gap", "enter": False}],
        "violation": True,
    }
    assert impl.clean_answer(None, False) == {"punches": [], "violation": False}


def test_post_json_roundtrip_and_errors(impl, vllm):
    vllm.reply = lambda payload: "hello"
    body = impl.post_json(f"{vllm.base_url}/chat/completions", {"model": "m"}, 5)
    assert body["choices"][0]["message"]["content"] == "hello"
    assert vllm.requests == [{"model": "m"}]
    vllm.status = 500
    with pytest.raises(RuntimeError, match="HTTP 500: boom"):
        impl.post_json(f"{vllm.base_url}/chat/completions", {}, 5)
    with pytest.raises(RuntimeError, match="request failed"):
        impl.post_json("http://127.0.0.1:9/v1/chat/completions", {}, 1)


def test_post_json_rejects_non_json(impl, monkeypatch):
    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"<html>"

    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout: _Response())
    with pytest.raises(RuntimeError, match="response is not JSON: <html>"):
        impl.post_json("http://x/v1", {}, 1)


def test_iter_jsonl_and_read_by_file(impl, tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"file": "a"}\n\n{"file": "b", "v": 1}\n', encoding="utf-8")
    assert list(impl.iter_jsonl(path)) == [(1, {"file": "a"}), (3, {"file": "b", "v": 1})]
    path.write_text('{"file": "a"}\nnot json\n{"x": 1}\n{"file": "a", "v": 2}\n', encoding="utf-8")
    assert impl.read_jsonl_by_file(path) == {"a": {"file": "a", "v": 2}}
    assert impl.read_jsonl_by_file(tmp_path / "missing.jsonl") == {}
    with pytest.raises(ValueError, match=r"rows.jsonl:2: invalid JSON"):
        list(impl.iter_jsonl(path))
