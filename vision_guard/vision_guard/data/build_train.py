"""Turn reviewed labels, the tailgate clip files, or a phantom-punching source into train.jsonl.

Every mode shuffles with seed 3407 and overwrites one train.jsonl.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from ..answers import violation_flag
from ..jsonl import iter_jsonl, write_jsonl
from ..paths import CLIPS_DIR, DATA_DIR, PHANTOM_PROMPT, RAW_DIR, TAILGATING_DIR
from .clips import index_clips, read_prompt, resolve_clip

SEED = 3407
# keep/gold are reviewed and usable. unreview and revise stay out of train.
REVIEWED = frozenset({"keep", "gold"})
IMAGE_MARK = "<image>"
VIDEO_MARK = "<video>"

DEFAULT_OUT = DATA_DIR / "train.jsonl"
LABELS_DIR = RAW_DIR / "finetune" / "data"
TAILGATE_PATH = RAW_DIR / "train" / "tailgate.jsonl"
TAILGATE_TRAIN_PATH = TAILGATING_DIR / "tail_gating_train.jsonl"
PHANTOM_PATH = DATA_DIR / "unsloth-fine-tune-v2.jsonl"

IMAGE_SYSTEM = "Bạn là Vision Guard. Nhìn ảnh CCTV và trả lời ngắn, chỉ dựa trên những gì thấy trong ảnh."
TAILGATE_PASSES_SYSTEM = """This is one short CCTV clip of turnstiles, about 10 seconds. The clip may start or end in the middle of a walk. Watch the whole clip. Decide from the video. Do not assume the clip is tailgating or not tailgating.

Layout: the dark marble floor at the bottom is the outside lobby. Three silver pedestals stand in a row (left, center, right). left_gap is the walking gap between the left and center pedestals. right_gap is the walking gap between the center and right pedestals. Use only left_gap or right_gap. The center pedestal is not a lane.
The wing is the glass panel in a gap. A closed wing is a narrow panel across the gap. An open wing sits against the pedestal. A person beside a wing is not passing.
The far left and far right glass walls are side gates, not lanes. Metal-detector arches and the X-ray machine are behind the pedestals. Walking there is not a lane pass.
Inbound = away from the camera, from the dark marble through a gap toward the arches. Outbound = toward the camera, onto the dark marble.

Write one pass only when a person finishes moving through left_gap or right_gap inside this clip. t is the time in seconds when they leave the gap. Use a whole second or a half-second, such as 2, 4.5, or 7.5.
Do not write a pass when the person only waits beside the wing, stands on the dark floor, or is at a side gate. Do not write a pass when the clip ends while they are still in the gap. Do not write a pass when the clip starts and they are already behind the gates. The same person may have many passes if they go in and later come out.
open starts at 1 the first time that gap's wing opens in this clip. If that wing closes and opens again, use the next number. Two people under different open numbers are separate passes.

violation is true only when two different person numbers have passes with the same gap, the same dir, and the same open, and the two times are 2 seconds apart or less. Otherwise violation is false.
These are false: only one pass, no passes, two people in different gaps, opposite directions, or different open numbers. Two people who pass at the same time in different gaps are false.

Reply with one JSON object only. Start with `{`. No markdown.
{
  "passes": [
    {"person": 1, "t": 1.5, "gap": "left_gap", "dir": "inbound", "open": 1}
  ],
  "violation": true or false
}
If nobody finishes a pass, use "passes": []."""


def _count_skipped(skipped: dict[str, int], review) -> None:
    key = review if isinstance(review, str) and review else "missing"
    skipped[key] = skipped.get(key, 0) + 1


def _write_shuffled(out_path: Path, rows: list[dict]) -> None:
    random.Random(SEED).shuffle(rows)
    write_jsonl(out_path, rows)


def _question(conversations: list) -> tuple[str, str]:
    human = next((turn for turn in conversations if turn.get("from") == "human"), None)
    gpt = next((turn for turn in conversations if turn.get("from") == "gpt"), None)
    if human is None or gpt is None:
        raise ValueError("missing human or gpt turn")
    question = str(human.get("value") or "")
    if question.startswith(IMAGE_MARK):
        question = question[len(IMAGE_MARK) :].lstrip()
    answer = str(gpt.get("value") or "").strip()
    question = question.strip()
    if not question or not answer:
        raise ValueError("empty question or answer")
    return question, answer


def build_image_labels(labels_dir: Path = LABELS_DIR, frames_root: Path = RAW_DIR, out_path: Path = DEFAULT_OUT) -> dict:
    """One single-image row per reviewed pair in <labels_dir>/*/labels.jsonl. A stale eval.jsonl is removed."""
    files = sorted(labels_dir.glob("*/labels.jsonl"))
    if not files:
        raise ValueError(f"no labels.jsonl under {labels_dir}")
    read = missing_image = 0
    images: set[str] = set()
    tasks: dict[str, int] = {}
    reviews: dict[str, int] = {}
    skipped: dict[str, int] = {}
    seen_ids = set()
    rows = []
    for path in files:
        for line_no, row in iter_jsonl(path):
            read += 1
            review = row.get("review")
            if review not in REVIEWED:
                _count_skipped(skipped, review)
                continue
            relative = row.get("image")
            if not isinstance(relative, str):
                raise ValueError(f"{path}:{line_no}: missing image path")
            image_path = (frames_root / relative).resolve()
            if not image_path.is_file():
                missing_image += 1
                continue
            try:
                question, answer = _question(row.get("conversations") or [])
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            pair_id = row.get("id")
            if pair_id in seen_ids:
                raise ValueError(f"{path}:{line_no}: duplicate id {pair_id}")
            seen_ids.add(pair_id)
            images.add(str(image_path))
            task = row.get("task") if isinstance(row.get("task"), str) else path.parent.name
            tasks[task] = tasks.get(task, 0) + 1
            reviews[review] = reviews.get(review, 0) + 1
            rows.append(
                {
                    "messages": [
                        {"role": "system", "content": IMAGE_SYSTEM},
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ],
                    "image": str(image_path),
                }
            )
    if not rows:
        raise ValueError("no reviewed rows to write")
    _write_shuffled(out_path, rows)
    stale_eval = out_path.parent / "eval.jsonl"
    if stale_eval.exists():
        stale_eval.unlink()
    return {
        "rows": len(rows),
        "images": len(images),
        "read": read,
        "dropped_missing_image": missing_image,
        "skipped_review": skipped,
        "review": reviews,
        "tasks": tasks,
        "path": str(out_path),
    }


def _clip_messages(conversations: list) -> tuple[list[dict], str]:
    """Keep every <image> mark. Qwen-VL inserts one frame at each token.

    A system turn, when present, stays a system message. Image tokens stay on
    the user turn so the trainer can bind one frame to each mark.
    """
    human = next((turn for turn in conversations if turn.get("from") == "human"), None)
    gpt = next((turn for turn in conversations if turn.get("from") == "gpt"), None)
    system = next((turn for turn in conversations if turn.get("from") == "system"), None)
    if human is None or gpt is None:
        raise ValueError("missing human or gpt turn")
    question = str(human.get("value") or "").strip()
    answer = str(gpt.get("value") or "").strip()
    if not question.startswith(IMAGE_MARK):
        raise ValueError("user text must start with <image>")
    if not answer:
        raise ValueError("empty answer")
    messages = []
    if system is not None:
        prompt = str(system.get("value") or "").strip()
        if not prompt:
            raise ValueError("empty system turn")
        messages.append({"role": "system", "content": prompt})
    messages.append({"role": "user", "content": question})
    messages.append({"role": "assistant", "content": answer})
    return messages, answer


def build_clip_jsonl(src: Path, raw_dir: Path = RAW_DIR, out_path: Path = DEFAULT_OUT) -> dict:
    """Frame-list clip rows. Image paths are resolved under raw_dir; repeated rows are kept."""
    if not src.is_file():
        raise ValueError(f"missing {src}")
    rows = []
    frames = set()
    violation = {"true": 0, "false": 0, "other": 0}
    for line_no, row in iter_jsonl(src):
        relative = row.get("images")
        if not isinstance(relative, list) or not relative or any(not isinstance(item, str) for item in relative):
            raise ValueError(f"{src}:{line_no}: expected an images list")
        image_paths = []
        for item in relative:
            image_path = (raw_dir / item).resolve()
            if not image_path.is_file():
                raise ValueError(f"{src}:{line_no}: image not found: {image_path}")
            image_paths.append(str(image_path))
            frames.add(str(image_path))
        try:
            messages, answer = _clip_messages(row.get("conversations") or [])
        except ValueError as exc:
            raise ValueError(f"{src}:{line_no}: {exc}") from exc
        question = next(message["content"] for message in messages if message["role"] == "user")
        marks = question.count(IMAGE_MARK)
        if marks != len(image_paths):
            raise ValueError(f"{src}:{line_no}: {marks} <image> tokens but {len(image_paths)} images")
        violation[violation_flag(answer)] += 1
        rows.append({"messages": messages, "images": image_paths})
    if not rows:
        raise ValueError(f"no rows to write from {src}")
    _write_shuffled(out_path, rows)
    return {
        "rows": len(rows),
        "frames": len(frames),
        "violation": violation,
        "source": str(src),
        "path": str(out_path),
    }


def _resolve_tailgate_video(filename: str, tailgating_dir: Path) -> Path:
    hits = list(tailgating_dir.rglob(filename))
    if not hits:
        raise ValueError(f"video not found under {tailgating_dir}: {filename}")
    if len(hits) > 1:
        raise ValueError(f"ambiguous video name {filename!r}: {[str(p) for p in hits]}")
    return hits[0].resolve()


def _passes_assistant(parsed: dict) -> str:
    if not isinstance(parsed, dict) or "passes" not in parsed or "violation" not in parsed:
        raise ValueError("parsed must contain passes and violation")
    return json.dumps(parsed, ensure_ascii=False, indent=2)


def build_tailgate_passes_video(tailgating_dir: Path = TAILGATING_DIR, out_path: Path = DEFAULT_OUT) -> dict:
    """Video SFT rows from <tailgating_dir>/review-passes-*.jsonl."""
    sources = sorted(tailgating_dir.glob("review-passes-*.jsonl"))
    if not sources:
        raise ValueError(f"no review-passes-*.jsonl under {tailgating_dir}")
    rows = []
    videos = set()
    violation = {"true": 0, "false": 0, "other": 0}
    skipped: dict[str, int] = {}
    for path in sources:
        for line_no, row in iter_jsonl(path):
            review = row.get("review")
            if review not in REVIEWED:
                _count_skipped(skipped, review)
                continue
            filename = row.get("file")
            if not isinstance(filename, str) or not filename.strip():
                raise ValueError(f"{path}:{line_no}: missing file")
            video_path = _resolve_tailgate_video(filename, tailgating_dir)
            parsed = row.get("parsed")
            if parsed is None and isinstance(row.get("raw"), str):
                parsed = json.loads(row["raw"])
            answer = _passes_assistant(parsed)
            flag = violation_flag(answer)
            violation[flag] = violation.get(flag, 0) + 1
            videos.add(str(video_path))
            rows.append(
                {
                    "messages": [
                        {"role": "system", "content": TAILGATE_PASSES_SYSTEM},
                        {"role": "user", "content": VIDEO_MARK},
                        {"role": "assistant", "content": answer},
                    ],
                    "videos": [str(video_path)],
                }
            )
    if not rows:
        raise ValueError("no reviewed rows to write")
    _write_shuffled(out_path, rows)
    return {
        "rows": len(rows),
        "videos": len(videos),
        "violation": violation,
        "skipped_review": skipped,
        "sources": [str(p) for p in sources],
        "path": str(out_path),
    }


def build_phantom_punching(
    src: Path = PHANTOM_PATH,
    clips_dir: Path = CLIPS_DIR,
    prompt_path: Path = PHANTOM_PROMPT,
    out_path: Path = DEFAULT_OUT,
) -> dict:
    """Rewrite phantom-punching rows onto local clips.

    Source rows are already ShareGPT messages plus a videos list. The listed
    paths point at another machine, so each filename is resolved under clips_dir.
    The system turn is replaced with the prompt file.
    """
    if not src.is_file():
        raise ValueError(f"missing {src}")
    prompt = read_prompt(prompt_path)
    index = index_clips(clips_dir)
    rows = []
    videos = set()
    violation = {"true": 0, "false": 0, "other": 0}
    for line_no, row in iter_jsonl(src):
        raw_videos = row.get("videos")
        if (
            not isinstance(raw_videos, list)
            or not raw_videos
            or any(not isinstance(item, str) or not item.strip() for item in raw_videos)
        ):
            raise ValueError(f"{src}:{line_no}: expected a videos list")
        where = f"{src}:{line_no}"
        local_videos = []
        for item in raw_videos:
            video_path = resolve_clip(index, Path(item).name, where, clips_dir)
            local_videos.append(str(video_path))
            videos.add(str(video_path))
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{where}: expected a messages list")
        user = next((turn for turn in messages if turn.get("role") == "user"), None)
        assistant = next((turn for turn in messages if turn.get("role") == "assistant"), None)
        if user is None or assistant is None:
            raise ValueError(f"{where}: missing user or assistant turn")
        question = str(user.get("content") or "").strip()
        answer = str(assistant.get("content") or "").strip()
        if not question.startswith(VIDEO_MARK):
            raise ValueError(f"{where}: user text must start with <video>")
        if not answer:
            raise ValueError(f"{where}: empty answer")
        marks = question.count(VIDEO_MARK)
        if marks != len(local_videos):
            raise ValueError(f"{where}: {marks} <video> tokens but {len(local_videos)} videos")
        violation[violation_flag(answer)] += 1
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ],
                "videos": local_videos,
            }
        )
    if not rows:
        raise ValueError(f"no rows to write from {src}")
    _write_shuffled(out_path, rows)
    return {
        "rows": len(rows),
        "videos": len(videos),
        "violation": violation,
        "source": str(src),
        "prompt": str(prompt_path),
        "clips": str(clips_dir),
        "path": str(out_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vision_guard build-data", description="Build trainning/data/train.jsonl")
    parser.add_argument("--tailgate", action="store_true", help="Build from raw-data/train/tailgate.jsonl and keep repeated clips")
    parser.add_argument("--tailgate-train", action="store_true", help="Build from raw-data/training-tail-gating/tail_gating_train.jsonl")
    parser.add_argument(
        "--tailgate-passes-video",
        action="store_true",
        help="Build video train.jsonl from training-tail-gating/review-passes-*.jsonl",
    )
    parser.add_argument(
        "--phantom-punching",
        action="store_true",
        help="Build video train.jsonl from a phantom-punching jsonl and raw-data/clips-10s",
    )
    parser.add_argument("--src", type=Path, default=PHANTOM_PATH, help="Phantom-punching source jsonl (used with --phantom-punching)")
    args = parser.parse_args(argv)
    flags = sum(bool(x) for x in (args.tailgate, args.tailgate_train, args.tailgate_passes_video, args.phantom_punching))
    if flags > 1:
        parser.error("choose only one build mode")
    if args.phantom_punching:
        summary = build_phantom_punching(args.src)
    elif args.tailgate_passes_video:
        summary = build_tailgate_passes_video()
    elif args.tailgate_train:
        summary = build_clip_jsonl(TAILGATE_TRAIN_PATH)
    elif args.tailgate:
        # Keep every row: the repeated v1/v2 decision clips are the only positive mass.
        summary = build_clip_jsonl(TAILGATE_PATH)
    else:
        summary = build_image_labels()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {summary['path']}")
    return 0
