"""SFT row checks and chat helpers (trainning/utils.py)."""

from __future__ import annotations

import json

import pytest

from conftest import touch, write_jsonl


def _row(user="<video>", videos=None, **extra):
    row = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": '{"violation": false}'},
        ]
    }
    if videos is not None:
        row["videos"] = videos
    row.update(extra)
    return row


def test_validate_counts_video_image_and_text_rows(impl, tmp_path):
    clip = touch(tmp_path / "a.mp4")
    frame = touch(tmp_path / "f.jpg")
    path = write_jsonl(
        tmp_path / "train.jsonl",
        [
            _row(videos=[str(clip)]),
            _row(user="<image><image>look", images=[str(frame), str(frame)]),
            _row(user="text only"),
        ],
    )
    path.write_text(path.read_text() + "\n\n", encoding="utf-8")
    assert impl.validate_messages_file(path) == 3


@pytest.mark.parametrize(
    "row, message",
    [
        ({"messages": []}, "expected a non-empty messages list"),
        ({"messages": [{"role": "bot", "content": "x"}]}, "unsupported role 'bot'"),
        (
            {"messages": [{"role": "user", "content": "q"}, {"role": "system", "content": "s"}, {"role": "assistant", "content": "a"}]},
            "system message must be first",
        ),
        ({"messages": [{"role": "user", "content": " "}, {"role": "assistant", "content": "a"}]}, "needs non-empty string content"),
        ({"messages": [{"role": "user", "content": "q"}]}, "need at least one user and one assistant turn"),
        (
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "q"}]},
            "last message must be the assistant reply",
        ),
        (_row(video="x.mp4"), "use videos (a list), not video"),
        (_row(), "<video> in the user text but no videos list"),
        (_row(videos=[]), "videos must be a list of paths"),
        (_row(user="hi <video>", videos=["x.mp4"]), "user content must start with <video>"),
        (_row(user="<video><video>", videos=["x.mp4"]), "2 <video> tokens but 1 videos"),
        (_row(videos=["/nope/x.mp4"]), "video not found: /nope/x.mp4"),
        (_row(user="<image>"), "<image> in the user text but no images list"),
        (_row(user="hi", images=["/nope.jpg"]), "user content must start with <image>"),
        (_row(user="<image>", images=["/nope.jpg"]), "image not found: /nope.jpg"),
        (_row(user="q", image="/nope.jpg"), "image not found: /nope.jpg"),
    ],
)
def test_validate_rejects_bad_rows(impl, tmp_path, row, message):
    path = write_jsonl(tmp_path / "train.jsonl", [row])
    with pytest.raises(ValueError) as exc:
        impl.validate_messages_file(path)
    assert message in str(exc.value)
    assert str(exc.value).startswith(f"{path}:1:")


def test_validate_rejects_invalid_json_and_empty_file(impl, tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{nope\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        impl.validate_messages_file(bad)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no examples"):
        impl.validate_messages_file(empty)


def test_bind_video_messages_splits_marks_in_order(impl):
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "<video>first<video>"},
        {"role": "assistant", "content": "a"},
    ]
    bound = impl.bind_video_messages(messages, ["a.mp4", "b.mp4"])
    assert bound[0] == messages[0] and bound[0] is not messages[0]
    assert bound[1]["content"] == [
        {"type": "video", "video": "a.mp4"},
        {"type": "text", "text": "first"},
        {"type": "video", "video": "b.mp4"},
    ]
    assert bound[2] == messages[2]


def test_bind_image_messages_keeps_leading_text_and_checks_count(impl):
    bound = impl.bind_image_messages([{"role": "user", "content": "hi<image>"}], ["f.jpg"])
    assert bound[0]["content"] == [{"type": "text", "text": "hi"}, {"type": "image", "image": "f.jpg"}]
    with pytest.raises(ValueError, match="1 <image> tokens but 2 files"):
        impl.bind_image_messages([{"role": "user", "content": "<image>"}], ["a", "b"])


def test_check_train_paths(impl, tmp_path):
    data = touch(tmp_path / "train.jsonl")
    impl.check_train_paths(tmp_path, data)
    with pytest.raises(ValueError, match="model path not found"):
        impl.check_train_paths(tmp_path / "missing", data)
    with pytest.raises(ValueError, match="data file not found"):
        impl.check_train_paths(tmp_path, tmp_path / "missing.jsonl")


class _Inner:
    pad_token = None
    eos_token = "<eos>"
    padding_side = "left"


class _Processor:
    def __init__(self, template: str = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\na<|im_end|>\n"):
        self.tokenizer = _Inner()
        self.template = template
        self.calls = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.calls.append((messages, tokenize, add_generation_prompt))
        return self.template


def test_prepare_padding_sets_inner_tokenizer(impl):
    processor = _Processor()
    impl.prepare_padding(processor)
    assert processor.tokenizer.pad_token == "<eos>"
    assert processor.tokenizer.padding_side == "right"


def test_messages_to_text_requires_qwen_markers(impl):
    processor = _Processor()
    text = impl.messages_to_text(processor, [{"role": "user", "content": "q"}])
    assert text == processor.template
    assert processor.calls[0][1:] == (False, False)
    with pytest.raises(ValueError, match="did not emit Qwen user/assistant markers"):
        impl.messages_to_text(_Processor(template="plain"), [])


def test_load_sft_dataset_keeps_media_rows_and_renders_text_rows(impl, tmp_path):
    clip = touch(tmp_path / "a.mp4")
    media = write_jsonl(tmp_path / "media.jsonl", [_row(videos=[str(clip)])])
    dataset = impl.load_sft_dataset(media)
    assert "videos" in dataset.column_names and len(dataset) == 1

    text = write_jsonl(tmp_path / "text.jsonl", [_row(user="q")])
    with pytest.raises(ValueError, match="text rows need a tokenizer"):
        impl.load_sft_dataset(text)
    rendered = impl.load_sft_dataset(text, _Processor())
    assert rendered.column_names == ["text"]
    assert rendered[0]["text"].startswith("<|im_start|>user")


def test_write_json(impl, tmp_path):
    path = tmp_path / "args.json"
    impl.write_json(path, {"b": 1, "a": [1]})
    assert path.read_text() == json.dumps({"b": 1, "a": [1]}, indent=2) + "\n"
