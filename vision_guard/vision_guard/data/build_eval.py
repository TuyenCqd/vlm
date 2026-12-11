"""Build a phantom-punching eval JSONL.

The default source is eval-llm_test.jsonl. --trained reads the v3 train file
and keeps one row per clip, dropping the repeated positive copies. Videos are
resolved under raw-data/clips-10s. The system turn is the phantom-punching prompt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..answers import answer_truth
from ..jsonl import iter_jsonl, write_jsonl
from ..paths import CLIPS_DIR, DATA_DIR, PHANTOM_PROMPT
from .build_train import REVIEWED, VIDEO_MARK
from .clips import index_clips, read_prompt, resolve_clip

DEFAULT_SRC = DATA_DIR / "eval-llm_test.jsonl"
DEFAULT_OUT = DATA_DIR / "eval-phantom.jsonl"
DEFAULT_TRAIN_SRC = DATA_DIR / "unsloth-fine-tune-v3.jsonl"
DEFAULT_TRAIN_OUT = DATA_DIR / "eval-phantom-train.jsonl"


def _eval_row(prompt: str, answer: str, video: Path, filename: str, truth: bool) -> dict:
    return {
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": VIDEO_MARK},
            {"role": "assistant", "content": answer},
        ],
        "videos": [str(video)],
        "file": filename,
        "truth": truth,
    }


def build_eval(src: Path, out: Path, clips_dir: Path = CLIPS_DIR, prompt_path: Path = PHANTOM_PROMPT) -> dict:
    if not src.is_file():
        raise ValueError(f"missing {src}")
    prompt = read_prompt(prompt_path)
    index = index_clips(clips_dir)
    rows = []
    skipped: dict[str, int] = {}
    violation = {"true": 0, "false": 0}
    for line_no, row in iter_jsonl(src):
        review = row.get("review")
        if review not in REVIEWED:
            key = review if isinstance(review, str) and review else "missing"
            skipped[key] = skipped.get(key, 0) + 1
            continue
        filename = row.get("file")
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(f"{src}:{line_no}: missing file")
        truth = row.get("truth")
        if not isinstance(truth, bool):
            raise ValueError(f"{src}:{line_no}: truth must be a boolean")
        parsed = row.get("parsed")
        if not isinstance(parsed, dict) or not isinstance(parsed.get("violation"), bool):
            raise ValueError(f"{src}:{line_no}: parsed.violation must be a boolean")
        if parsed["violation"] != truth:
            raise ValueError(f"{src}:{line_no}: truth does not match parsed.violation")
        video = resolve_clip(index, filename, f"{src}:{line_no}", clips_dir)
        violation["true" if truth else "false"] += 1
        rows.append(_eval_row(prompt, json.dumps(parsed, ensure_ascii=False, indent=2), video, filename, truth))
    if not rows:
        raise ValueError(f"no reviewed rows to write from {src}")
    write_jsonl(out, rows)
    return {
        "rows": len(rows),
        "violation": violation,
        "skipped_review": skipped,
        "source": str(src),
        "prompt": str(prompt_path),
        "clips": str(clips_dir),
        "path": str(out),
    }


def build_trained_eval(src: Path, out: Path, clips_dir: Path = CLIPS_DIR, prompt_path: Path = PHANTOM_PROMPT) -> dict:
    """One row per clip from the train file. Positive clips are stored more than once there."""
    if not src.is_file():
        raise ValueError(f"missing {src}")
    prompt = read_prompt(prompt_path)
    index = index_clips(clips_dir)
    rows = []
    seen: set[str] = set()
    dropped = 0
    violation = {"true": 0, "false": 0}
    for line_no, row in iter_jsonl(src):
        raw_videos = row.get("videos")
        if not isinstance(raw_videos, list) or len(raw_videos) != 1 or not isinstance(raw_videos[0], str):
            raise ValueError(f"{src}:{line_no}: expected one video path")
        filename = Path(raw_videos[0]).name
        if filename in seen:
            dropped += 1
            continue
        where = f"{src}:{line_no}"
        messages = row.get("messages")
        if not isinstance(messages, list):
            raise ValueError(f"{where}: expected a messages list")
        assistant = next((turn for turn in messages if turn.get("role") == "assistant"), None)
        if assistant is None:
            raise ValueError(f"{where}: missing assistant turn")
        answer = str(assistant.get("content") or "").strip()
        truth = answer_truth(answer, where)
        video = resolve_clip(index, filename, where, clips_dir)
        seen.add(filename)
        violation["true" if truth else "false"] += 1
        rows.append(_eval_row(prompt, answer, video, filename, truth))
    if not rows:
        raise ValueError(f"no rows to write from {src}")
    write_jsonl(out, rows)
    return {
        "rows": len(rows),
        "dropped_duplicates": dropped,
        "violation": violation,
        "source": str(src),
        "prompt": str(prompt_path),
        "clips": str(clips_dir),
        "path": str(out),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vision_guard build-eval", description="Build a phantom-punching eval JSONL")
    parser.add_argument("--trained", action="store_true", help="Build one row per trained clip, dropping repeated positives")
    parser.add_argument("--src", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.trained:
        summary = build_trained_eval(args.src or DEFAULT_TRAIN_SRC, args.out or DEFAULT_TRAIN_OUT)
    else:
        summary = build_eval(args.src or DEFAULT_SRC, args.out or DEFAULT_OUT)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {summary['path']}")
    return 0
