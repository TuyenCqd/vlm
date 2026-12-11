"""SFT row checks, chat formatting and the assistant-only collator."""

from __future__ import annotations

import json
from pathlib import Path

# Loss starts after the assistant header, so the empty <think> block this
# model's template writes stays part of the trained reply.
USER_PART = "<|im_start|>user\n"
ASSISTANT_PART = "<|im_start|>assistant\n"
VIDEO_MARK = "<video>"
IMAGE_MARK = "<image>"
ROLES = frozenset({"system", "user", "assistant"})


def validate_messages_file(path: Path) -> int:
    """Check ShareGPT rows before loading the model. Returns the example count."""
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
            messages = row.get("messages")
            _check_messages(messages, path, line_no)
            image = row.get("image")
            if image is not None and (not isinstance(image, str) or not Path(image).is_file()):
                raise ValueError(f"{path}:{line_no}: image not found: {image}")
            user_text = user_text_of(messages)
            _check_videos(row, user_text, path, line_no)
            _check_images(row, user_text, path, line_no)
            count += 1
    if count == 0:
        raise ValueError(f"{path}: no examples")
    return count


def _check_messages(messages: object, path: Path, line_no: int) -> None:
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{path}:{line_no}: expected a non-empty messages list")
    roles: list[str] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"{path}:{line_no}: message {index} is not an object")
        role = message.get("role")
        content = message.get("content")
        if role not in ROLES:
            raise ValueError(f"{path}:{line_no}: unsupported role {role!r}")
        if role == "system" and index != 0:
            raise ValueError(f"{path}:{line_no}: system message must be first")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"{path}:{line_no}: message {index} needs non-empty string content "
                "(image content is not supported by this script)"
            )
        roles.append(role)
    if "user" not in roles or "assistant" not in roles:
        raise ValueError(f"{path}:{line_no}: need at least one user and one assistant turn")
    if roles[-1] != "assistant":
        raise ValueError(f"{path}:{line_no}: last message must be the assistant reply")


def user_text_of(messages: object) -> str:
    if not isinstance(messages, list):
        return ""
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            return content if isinstance(content, str) else ""
    return ""


def _check_videos(row: dict, user_text: str, path: Path, line_no: int) -> None:
    """A clip row uses a videos list, one path per <video> mark, and no lone video string."""
    if "video" in row:
        raise ValueError(f"{path}:{line_no}: use videos (a list), not video")
    videos = row.get("videos")
    marks = user_text.count(VIDEO_MARK)
    if videos is None:
        if marks:
            raise ValueError(f"{path}:{line_no}: <video> in the user text but no videos list")
        return
    if not isinstance(videos, list) or not videos or any(not isinstance(clip, str) for clip in videos):
        raise ValueError(f"{path}:{line_no}: videos must be a list of paths")
    if not user_text.startswith(VIDEO_MARK):
        raise ValueError(f"{path}:{line_no}: user content must start with <video>")
    if marks != len(videos):
        raise ValueError(f"{path}:{line_no}: {marks} <video> tokens but {len(videos)} videos")
    for clip in videos:
        if not Path(clip).is_file():
            raise ValueError(f"{path}:{line_no}: video not found: {clip}")


def _check_images(row: dict, user_text: str, path: Path, line_no: int) -> None:
    """A frame row uses an images list, one path per <image> mark."""
    images = row.get("images")
    marks = user_text.count(IMAGE_MARK)
    if images is None:
        if marks:
            raise ValueError(f"{path}:{line_no}: <image> in the user text but no images list")
        return
    if not isinstance(images, list) or not images or any(not isinstance(frame, str) for frame in images):
        raise ValueError(f"{path}:{line_no}: images must be a list of paths")
    if not user_text.startswith(IMAGE_MARK):
        raise ValueError(f"{path}:{line_no}: user content must start with <image>")
    if marks != len(images):
        raise ValueError(f"{path}:{line_no}: {marks} <image> tokens but {len(images)} images")
    for frame in images:
        if not Path(frame).is_file():
            raise ValueError(f"{path}:{line_no}: image not found: {frame}")


def bind_media_messages(messages: list, paths: list, mark: str, part_type: str) -> list:
    """Turn each media mark into a content block, in order, for the chat template."""
    media = list(paths)
    bound = []
    for message in messages:
        content = message.get("content")
        if message.get("role") != "user" or not isinstance(content, str):
            bound.append(dict(message))
            continue
        pieces = content.split(mark)
        if len(pieces) - 1 != len(media):
            raise ValueError(f"{len(pieces) - 1} {mark} tokens but {len(media)} files")
        parts = []
        if pieces[0]:
            parts.append({"type": "text", "text": pieces[0]})
        for index, piece in enumerate(pieces[1:]):
            parts.append({"type": part_type, part_type: media[index]})
            if piece:
                parts.append({"type": "text", "text": piece})
        bound.append({**message, "content": parts})
    return bound


def bind_video_messages(messages: list, videos: list) -> list:
    return bind_media_messages(messages, videos, VIDEO_MARK, "video")


def bind_image_messages(messages: list, images: list) -> list:
    return bind_media_messages(messages, images, IMAGE_MARK, "image")


def check_train_paths(model_path: Path, data_path: Path) -> None:
    """Fail before the model loads when the model dir or train file is missing."""
    if not model_path.is_dir():
        raise ValueError(f"model path not found: {model_path}")
    if not data_path.is_file():
        raise ValueError(f"data file not found: {data_path}")


_PYAV_VIDEO_PATCH = False


def _torchcodec_loadable() -> bool:
    try:
        from torchcodec._internally_replaced_utils import load_core_libraries

        load_core_libraries()
        return True
    except Exception:
        return False


def ensure_video_decode_backend() -> str:
    """Use torchcodec when FFmpeg libs are present; else patch fetch_videos at class level (not on the processor)."""
    global _PYAV_VIDEO_PATCH
    if _torchcodec_loadable():
        return "torchcodec"
    if _PYAV_VIDEO_PATCH:
        return "pyav"
    from transformers.video_processing_utils import BaseVideoProcessor
    from transformers.video_utils import load_video

    def fetch_videos_pyav(self, video_url_or_urls, sample_indices_fn=None):
        if isinstance(video_url_or_urls, list):
            return list(
                zip(*[self.fetch_videos(x, sample_indices_fn=sample_indices_fn) for x in video_url_or_urls])
            )
        return load_video(video_url_or_urls, backend="pyav", sample_indices_fn=sample_indices_fn)

    BaseVideoProcessor.fetch_videos = fetch_videos_pyav
    _PYAV_VIDEO_PATCH = True
    return "pyav"


def prepare_padding(tokenizer) -> None:
    """Right-pad for training. Vision processors keep the pad token on the inner tokenizer."""
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    if getattr(text_tokenizer, "pad_token", None) is None:
        text_tokenizer.pad_token = text_tokenizer.eos_token
    text_tokenizer.padding_side = "right"


def messages_to_text(tokenizer, messages: list) -> str:
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    if not isinstance(text, str) or ASSISTANT_PART not in text or USER_PART not in text:
        raise ValueError("chat template did not emit Qwen user/assistant markers")
    return text


def load_text_dataset(path: Path, tokenizer):
    """Load a messages JSONL and render each row with the Qwen chat template."""
    from datasets import load_dataset

    dataset = load_dataset("json", data_files={"data": str(path)}, split="data")

    def to_text(example: dict) -> dict:
        return {"text": messages_to_text(tokenizer, example["messages"])}

    return dataset.map(to_text, remove_columns=dataset.column_names)


def load_sft_dataset(path: Path, tokenizer=None):
    """Load SFT JSONL. Rows with an image path stay multimodal; text rows are rendered."""
    from datasets import load_dataset

    dataset = load_dataset("json", data_files={"data": str(path)}, split="data")
    if any(name in dataset.column_names for name in ("image", "images", "videos")):
        return dataset
    if tokenizer is None:
        raise ValueError(f"{path}: text rows need a tokenizer")
    return load_text_dataset(path, tokenizer)


def make_assistant_only_collator(processor, max_length: int, frame_max_pixels: int | None = None):
    """Vision collator whose labels cover only the final assistant reply.

    TRL's vision collator sets labels to every non-pad token, so image
    placeholders (~97% of a 1080p sample) and the prompt dominate the loss.
    Here everything up to and including the last ``<|im_start|>assistant\\n``
    header is masked. Call this after ``unsloth`` and ``trl`` are importable.
    """
    import torch
    from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

    text_tokenizer = getattr(processor, "tokenizer", processor)
    header = text_tokenizer(ASSISTANT_PART, add_special_tokens=False)["input_ids"]
    im_end = text_tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not header or im_end is None or im_end < 0:
        raise ValueError("tokenizer does not expose the Qwen assistant header / <|im_end|> ids")

    class AssistantOnlyCollator(DataCollatorForVisionLanguageModeling):
        _reported = False

        def _collate_marked(self, examples, key: str, bind, *, truncate: bool, image_size: dict | None):
            import transformers
            from packaging.version import Version

            processor_kwargs = {
                "padding": True,
                "padding_side": "right",
                "truncation": truncate and self.max_length is not None,
                "add_special_tokens": False,
            }
            if truncate and self.max_length is not None:
                processor_kwargs["max_length"] = self.max_length
            if image_size is not None:
                processor_kwargs["images_kwargs"] = {"size": image_size}
            messages = [bind(example["messages"], example[key]) for example in examples]
            template_kwargs = (
                {"processor_kwargs": processor_kwargs}
                if Version(transformers.__version__) >= Version("5.4.0")
                else processor_kwargs
            )
            return self.processor.apply_chat_template(
                messages,
                chat_template=self.chat_template,
                tokenize=True,
                return_dict=True,
                return_tensors=self.return_tensors,
                **template_kwargs,
            )

        def torch_call(self, examples):
            user = user_text_of(examples[0].get("messages"))
            if "videos" in examples[0]:
                batch = self._collate_marked(examples, "videos", bind_video_messages, truncate=True, image_size=None)
            elif "images" in examples[0] and IMAGE_MARK in user:
                image_size = None
                if frame_max_pixels is not None:
                    image_size = {"shortest_edge": 65536, "longest_edge": frame_max_pixels}
                batch = self._collate_marked(
                    examples,
                    "images",
                    bind_image_messages,
                    truncate=False,
                    image_size=image_size,
                )
            elif "input_ids" in examples[0]:
                raise ValueError(
                    "dataset was pre-tokenized (input_ids only). For video rows use "
                    "dataset_kwargs={'skip_prepare_dataset': True} in SFTConfig."
                )
            else:
                batch = super().torch_call(examples)
            input_ids = batch["input_ids"]
            labels = torch.full_like(input_ids, -100)
            width = len(header)
            for row in range(input_ids.size(0)):
                ids = input_ids[row].tolist()
                start = -1
                for pos in range(len(ids) - width, -1, -1):
                    if ids[pos : pos + width] == header:
                        start = pos + width
                        break
                real = int(batch["attention_mask"][row].sum())
                if start < 0 or im_end not in ids[start:real]:
                    raise ValueError(
                        f"sample {row}: assistant reply missing or truncated "
                        f"(length {real}, max_length {max_length}); raise MAX_SEQ_LENGTH "
                        "or drop this image"
                    )
                labels[row, start:real] = input_ids[row, start:real]
            batch["labels"] = labels
            if not AssistantOnlyCollator._reported:
                AssistantOnlyCollator._reported = True
                total = int(batch["attention_mask"].sum())
                kept = int((labels != -100).sum())
                print(
                    f"[collator] first batch: {kept}/{total} tokens carry loss "
                    f"({100 * kept / total:.2f}%), expected about 1%"
                )
            return batch

    return AssistantOnlyCollator(
        processor=processor,
        max_length=max_length,
        completion_only_loss=False,
        assistant_only_loss=False,
    )
