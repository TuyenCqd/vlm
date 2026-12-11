"""Train/eval JSONL builders (trainning/build_data.py, build_eval.py, build_punch_windows.py)."""

from __future__ import annotations

import json
import random
import subprocess

import pytest

from conftest import read_jsonl, touch, write_jsonl

SEED = 3407


def _shuffled(rows):
    rows = list(rows)
    random.Random(SEED).shuffle(rows)
    return rows


def _human(value, answer, system=None):
    turns = [{"from": "human", "value": value}, {"from": "gpt", "value": answer}]
    if system is not None:
        turns.insert(0, {"from": "system", "value": system})
    return turns


# --- image labels (default mode) ---
def test_build_image_labels(impl, tmp_path):
    frames = tmp_path / "raw"
    touch(frames / "img" / "a.jpg")
    touch(frames / "img" / "b.jpg")
    labels = tmp_path / "labels"
    write_jsonl(
        labels / "taskA" / "labels.jsonl",
        [
            {"id": 1, "image": "img/a.jpg", "review": "keep", "conversations": _human("<image> Q1 ", " A1 ")},
            {"id": 2, "image": "img/b.jpg", "review": "gold", "task": "custom", "conversations": _human("Q2", "A2")},
            {"id": 3, "image": "img/b.jpg", "review": "revise", "conversations": _human("Q3", "A3")},
            {"id": 4, "image": "img/b.jpg", "conversations": _human("Q4", "A4")},
            {"id": 5, "image": "img/missing.jpg", "review": "keep", "conversations": _human("Q5", "A5")},
        ],
    )
    out = tmp_path / "data" / "train.jsonl"
    stale = touch(out.parent / "eval.jsonl")
    summary = impl.build_image_labels(labels, frames, out)
    assert not stale.exists()
    assert summary == {
        "rows": 2,
        "images": 2,
        "read": 5,
        "dropped_missing_image": 1,
        "skipped_review": {"revise": 1, "missing": 1},
        "review": {"keep": 1, "gold": 1},
        "tasks": {"taskA": 1, "custom": 1},
        "path": str(out),
    }
    system = impl.IMAGE_SYSTEM
    expected = _shuffled(
        [
            {
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1"}],
                "image": str((frames / "img" / "a.jpg").resolve()),
            },
            {
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": "Q2"}, {"role": "assistant", "content": "A2"}],
                "image": str((frames / "img" / "b.jpg").resolve()),
            },
        ]
    )
    assert read_jsonl(out) == expected


def test_build_image_labels_errors(impl, tmp_path):
    with pytest.raises(ValueError, match="no labels.jsonl under"):
        impl.build_image_labels(tmp_path / "none", tmp_path, tmp_path / "train.jsonl")
    touch(tmp_path / "a.jpg")
    labels = tmp_path / "labels"
    row = {"id": 1, "image": "a.jpg", "review": "keep", "conversations": _human("Q", "A")}
    write_jsonl(labels / "t" / "labels.jsonl", [row, row])
    with pytest.raises(ValueError, match="labels.jsonl:2: duplicate id 1"):
        impl.build_image_labels(labels, tmp_path, tmp_path / "train.jsonl")
    write_jsonl(labels / "t" / "labels.jsonl", [{**row, "conversations": _human("", "A")}])
    with pytest.raises(ValueError, match="labels.jsonl:1: empty question or answer"):
        impl.build_image_labels(labels, tmp_path, tmp_path / "train.jsonl")
    write_jsonl(labels / "t" / "labels.jsonl", [{**row, "review": "revise"}])
    with pytest.raises(ValueError, match="no reviewed rows to write"):
        impl.build_image_labels(labels, tmp_path, tmp_path / "train.jsonl")


# --- frame-list clips (--tailgate / --tailgate-train) ---
def test_build_clip_jsonl(impl, tmp_path):
    raw = tmp_path / "raw"
    for name in ("f1.jpg", "f2.jpg", "f3.jpg"):
        touch(raw / "frames" / name)
    src = write_jsonl(
        tmp_path / "tailgate.jsonl",
        [
            {"images": ["frames/f1.jpg", "frames/f2.jpg"], "conversations": _human("<image><image>q", '{"violation": true}', system=" S ")},
            {"images": ["frames/f3.jpg"], "conversations": _human("<image>q", '{"violation":false}')},
            {"images": ["frames/f3.jpg"], "conversations": _human("<image>q", "free text")},
        ],
    )
    out = tmp_path / "data" / "train.jsonl"
    summary = impl.build_clip_jsonl(src, raw, out)
    assert summary == {
        "rows": 3,
        "frames": 3,
        "violation": {"true": 1, "false": 1, "other": 1},
        "source": str(src),
        "path": str(out),
    }
    rows = read_jsonl(out)
    first = next(row for row in rows if len(row["images"]) == 2)
    assert first["messages"][0] == {"role": "system", "content": "S"}
    assert first["images"] == [str((raw / "frames" / n).resolve()) for n in ("f1.jpg", "f2.jpg")]
    no_system = next(row for row in rows if row["messages"][-1]["content"] == "free text")
    assert [m["role"] for m in no_system["messages"]] == ["user", "assistant"]


@pytest.mark.parametrize(
    "row, message",
    [
        ({"images": "x"}, "expected an images list"),
        ({"images": ["nope.jpg"]}, "image not found"),
        ({"images": ["f.jpg"], "conversations": _human("q", "a")}, "user text must start with <image>"),
        ({"images": ["f.jpg"], "conversations": _human("<image><image>", "a")}, "2 <image> tokens but 1 images"),
        ({"images": ["f.jpg"], "conversations": _human("<image>", "a", system=" ")}, "empty system turn"),
        ({"images": ["f.jpg"], "conversations": [{"from": "gpt", "value": "a"}]}, "missing human or gpt turn"),
    ],
)
def test_build_clip_jsonl_errors(impl, tmp_path, row, message):
    touch(tmp_path / "f.jpg")
    src = write_jsonl(tmp_path / "src.jsonl", [row])
    with pytest.raises(ValueError, match=message):
        impl.build_clip_jsonl(src, tmp_path, tmp_path / "train.jsonl")


def test_build_clip_jsonl_missing_source(impl, tmp_path):
    with pytest.raises(ValueError, match="missing"):
        impl.build_clip_jsonl(tmp_path / "nope.jsonl", tmp_path, tmp_path / "train.jsonl")


# --- tailgate passes video (--tailgate-passes-video) ---
def test_build_tailgate_passes_video(impl, tmp_path):
    root = tmp_path / "training-tail-gating"
    touch(root / "positives-10s" / "a.mp4")
    touch(root / "neg" / "b.mp4")
    parsed = {"passes": [{"person": 1, "t": 1.5, "gap": "left_gap", "dir": "inbound", "open": 1}], "violation": False}
    write_jsonl(
        root / "review-passes-1.jsonl",
        [
            {"file": "a.mp4", "review": "keep", "parsed": {"passes": [], "violation": True}},
            {"file": "b.mp4", "review": "unreview", "parsed": parsed},
        ],
    )
    write_jsonl(root / "review-passes-2.jsonl", [{"file": "b.mp4", "review": "gold", "raw": json.dumps(parsed)}])
    out = tmp_path / "data" / "train.jsonl"
    summary = impl.build_tailgate_passes_video(root, out)
    assert summary == {
        "rows": 2,
        "videos": 2,
        "violation": {"true": 1, "false": 1, "other": 0},
        "skipped_review": {"unreview": 1},
        "sources": [str(root / "review-passes-1.jsonl"), str(root / "review-passes-2.jsonl")],
        "path": str(out),
    }
    rows = read_jsonl(out)
    by_video = {row["videos"][0]: row for row in rows}
    b = by_video[str((root / "neg" / "b.mp4").resolve())]
    assert b["messages"] == [
        {"role": "system", "content": impl.TAILGATE_PASSES_SYSTEM},
        {"role": "user", "content": "<video>"},
        {"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False, indent=2)},
    ]


def test_build_tailgate_passes_video_errors(impl, tmp_path):
    with pytest.raises(ValueError, match="no review-passes-"):
        impl.build_tailgate_passes_video(tmp_path, tmp_path / "train.jsonl")
    touch(tmp_path / "x" / "a.mp4")
    touch(tmp_path / "y" / "a.mp4")
    write_jsonl(tmp_path / "review-passes-1.jsonl", [{"file": "a.mp4", "review": "keep", "parsed": {"passes": [], "violation": False}}])
    with pytest.raises(ValueError, match="ambiguous video name 'a.mp4'"):
        impl.build_tailgate_passes_video(tmp_path, tmp_path / "train.jsonl")
    write_jsonl(tmp_path / "review-passes-1.jsonl", [{"file": "zz.mp4", "review": "keep"}])
    with pytest.raises(ValueError, match="video not found under"):
        impl.build_tailgate_passes_video(tmp_path, tmp_path / "train.jsonl")


# --- phantom punching video (--phantom-punching) ---
def _phantom_row(video, answer='{"punches": [], "violation": false}', user="<video>"):
    return {
        "messages": [
            {"role": "system", "content": "old prompt"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ],
        "videos": [video],
    }


def test_build_phantom_punching(impl, tmp_path):
    clips = tmp_path / "clips-10s"
    touch(clips / "camera28" / "a.mp4")
    touch(clips / "positive" / "p.mp4")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("  NEW PROMPT \n", encoding="utf-8")
    src = write_jsonl(
        tmp_path / "src.jsonl",
        [
            _phantom_row("/other/machine/a.mp4"),
            _phantom_row("/elsewhere/p.mp4", answer='{"violation": true}'),
            _phantom_row("/elsewhere/p.mp4", answer='{"violation": true}'),
        ],
    )
    out = tmp_path / "data" / "train.jsonl"
    summary = impl.build_phantom_punching(src, clips, prompt, out)
    assert summary == {
        "rows": 3,
        "videos": 2,
        "violation": {"true": 2, "false": 1, "other": 0},
        "source": str(src),
        "prompt": str(prompt),
        "clips": str(clips),
        "path": str(out),
    }
    rows = read_jsonl(out)
    assert {row["messages"][0]["content"] for row in rows} == {"NEW PROMPT"}
    assert sorted(row["videos"][0] for row in rows) == sorted(
        [str((clips / "camera28" / "a.mp4").resolve())] + [str((clips / "positive" / "p.mp4").resolve())] * 2
    )


@pytest.mark.parametrize(
    "row, message",
    [
        ({"videos": []}, "expected a videos list"),
        (_phantom_row("/x/missing.mp4"), "video not found under"),
        (_phantom_row("/x/a.mp4", user="hi"), "user text must start with <video>"),
        (_phantom_row("/x/a.mp4", user="<video><video>"), "2 <video> tokens but 1 videos"),
        (_phantom_row("/x/a.mp4", answer=" "), "empty answer"),
        ({"videos": ["/x/a.mp4"], "messages": [{"role": "user", "content": "<video>"}]}, "missing user or assistant turn"),
    ],
)
def test_build_phantom_punching_errors(impl, tmp_path, row, message):
    touch(tmp_path / "clips" / "a.mp4")
    prompt = tmp_path / "p.txt"
    prompt.write_text("P", encoding="utf-8")
    src = write_jsonl(tmp_path / "src.jsonl", [row])
    with pytest.raises(ValueError, match=message):
        impl.build_phantom_punching(src, tmp_path / "clips", prompt, tmp_path / "train.jsonl")


def test_build_phantom_punching_needs_prompt_and_clips(impl, tmp_path):
    src = write_jsonl(tmp_path / "src.jsonl", [_phantom_row("/x/a.mp4")])
    empty = tmp_path / "empty.txt"
    empty.write_text(" \n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        impl.build_phantom_punching(src, tmp_path, tmp_path / "nope.txt", tmp_path / "train.jsonl")
    with pytest.raises(ValueError, match="empty prompt"):
        impl.build_phantom_punching(src, tmp_path, empty, tmp_path / "train.jsonl")
    empty.write_text("P", encoding="utf-8")
    no_clips = tmp_path / "noclips"
    no_clips.mkdir()
    with pytest.raises(ValueError, match="no mp4 under"):
        impl.build_phantom_punching(src, no_clips, empty, tmp_path / "train.jsonl")


# --- eval builders ---
def test_build_eval_from_reviewed_labels(impl, tmp_path):
    clips = tmp_path / "clips"
    touch(clips / "c28" / "a.mp4")
    touch(clips / "c30" / "b.mp4")
    prompt = tmp_path / "p.txt"
    prompt.write_text("PROMPT\n", encoding="utf-8")
    src = write_jsonl(
        tmp_path / "eval-llm_test.jsonl",
        [
            {"file": "a.mp4", "review": "keep", "truth": True, "parsed": {"punches": [{"t": 1}], "violation": True}},
            {"file": "b.mp4", "review": "gold", "truth": False, "parsed": {"punches": [], "violation": False}},
            {"file": "b.mp4", "review": "drop", "truth": False, "parsed": {"violation": False}},
        ],
    )
    out = tmp_path / "eval.jsonl"
    summary = impl.build_eval(src, out, clips, prompt)
    assert summary == {
        "rows": 2,
        "violation": {"true": 1, "false": 1},
        "skipped_review": {"drop": 1},
        "source": str(src),
        "prompt": str(prompt),
        "clips": str(clips),
        "path": str(out),
    }
    assert read_jsonl(out)[0] == {
        "messages": [
            {"role": "system", "content": "PROMPT"},
            {"role": "user", "content": "<video>"},
            {"role": "assistant", "content": json.dumps({"punches": [{"t": 1}], "violation": True}, indent=2)},
        ],
        "videos": [str((clips / "c28" / "a.mp4").resolve())],
        "file": "a.mp4",
        "truth": True,
    }


@pytest.mark.parametrize(
    "row, message",
    [
        ({"review": "keep"}, "missing file"),
        ({"review": "keep", "file": "a.mp4", "truth": "yes"}, "truth must be a boolean"),
        ({"review": "keep", "file": "a.mp4", "truth": True, "parsed": {}}, "parsed.violation must be a boolean"),
        ({"review": "keep", "file": "a.mp4", "truth": True, "parsed": {"violation": False}}, "truth does not match parsed.violation"),
    ],
)
def test_build_eval_errors(impl, tmp_path, row, message):
    touch(tmp_path / "clips" / "a.mp4")
    prompt = tmp_path / "p.txt"
    prompt.write_text("P", encoding="utf-8")
    src = write_jsonl(tmp_path / "src.jsonl", [row])
    with pytest.raises(ValueError, match=message):
        impl.build_eval(src, tmp_path / "out.jsonl", tmp_path / "clips", prompt)


def test_build_trained_eval_drops_repeats(impl, tmp_path):
    clips = tmp_path / "clips"
    touch(clips / "a.mp4")
    touch(clips / "b.mp4")
    prompt = tmp_path / "p.txt"
    prompt.write_text("P", encoding="utf-8")
    src = write_jsonl(
        tmp_path / "train.jsonl",
        [
            _phantom_row("/r/a.mp4", answer='{"violation": true}'),
            _phantom_row("/r/a.mp4", answer='{"violation": true}'),
            _phantom_row("/r/b.mp4", answer='x {"violation": false} y'),
        ],
    )
    out = tmp_path / "eval-train.jsonl"
    summary = impl.build_trained_eval(src, out, clips, prompt)
    assert summary["rows"] == 2 and summary["dropped_duplicates"] == 1
    assert summary["violation"] == {"true": 1, "false": 1}
    rows = read_jsonl(out)
    assert [(row["file"], row["truth"]) for row in rows] == [("a.mp4", True), ("b.mp4", False)]
    assert rows[1]["messages"][2]["content"] == 'x {"violation": false} y'


# --- post-punch windows ---
def test_build_punch_windows(impl, tmp_path, real_clip):
    cam = tmp_path / "camera28"
    cam.mkdir()
    early = cam / "early.mp4"
    late = cam / "late.mp4"
    none = cam / "none.mp4"
    for path in (early, late, none):
        path.write_bytes(real_clip.read_bytes())
    late_answer = json.dumps({"punches": [{"t": 2.5, "enter": False}], "violation": True})
    rows = [
        _phantom_row(str(late), answer=late_answer),
        _phantom_row(str(late), answer=late_answer),
        _phantom_row(str(early), answer=json.dumps({"punches": [{"t": 1.0, "enter": True}], "violation": False})),
        _phantom_row(str(none), answer=json.dumps({"punches": [], "violation": False})),
    ]
    train = write_jsonl(tmp_path / "train-v9.jsonl", rows)
    out = tmp_path / "train-window-v9.jsonl"
    windows = tmp_path / "windows"
    summary = impl.build_punch_windows(train, out, windows)
    assert summary == {
        "full_rows": 4,
        "windows": 1,
        "total": 5,
        "kinds": {"violation_true": 1, "enter_true_only": 0, "mixed_false": 0},
        "skipped": {"no_punch": 1, "too_early": 1, "too_short": 0},
        "path": str(out),
    }
    written = read_jsonl(out)
    assert written[:4] == rows
    dest = windows / "camera28__late__t1.0.mp4"
    assert written[4] == {"messages": rows[0]["messages"], "videos": [str(dest)]}
    duration = float(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(dest)],
            text=True,
        )
    )
    assert 2.5 <= duration <= 3.5
