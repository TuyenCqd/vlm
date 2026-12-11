"""Build a phantom-punching review file and pre-label it with llm_test.

Positives are the 2/12 manual clips whose violation_type is phantom_punching
or both. Negatives are three times that count, drawn from
phantom-punching-filter.txt. Negatives use prompts/negative_promt.txt,
positives use prompts/positive_promt.txt (rewritten from the negative one).
"""

from __future__ import annotations

import argparse
import base64
import json
import random
from pathlib import Path

from ..answers import as_bool, parse_answer
from ..jsonl import read_jsonl
from ..paths import CLIPS_0212_DIR, NEGATIVE_PROMPT, POSITIVE_PROMPT, TRAIN_DIR
from ..vllm import chat_url, first_content, post_json, video_chat

MANUAL = TRAIN_DIR / "review-passes-manual.jsonl"
NEGATIVE_DIR = CLIPS_0212_DIR / "camera30"
FILTER = CLIPS_0212_DIR / "phantom-punching-filter.txt"
OUT = TRAIN_DIR / "review-phantom-punching.jsonl"
BASE_URL = "http://107.120.93.23:31169/v1"
MODEL = "llm_test"
SEED = 3407
GAPS = {"left_gap", "right_gap"}


def positives(manual: Path = MANUAL, negative_dir: Path = NEGATIVE_DIR) -> list[Path]:
    chosen: dict[str, Path] = {}
    for row in read_jsonl(manual):
        kind = str((row.get("parsed") or {}).get("violation_type") or "")
        if kind not in {"phantom_punching", "both"}:
            continue
        name = str(row.get("file") or "")
        if not name.startswith("2026-12-02"):
            continue
        path = negative_dir / name
        if not path.is_file():
            raise ValueError(f"missing positive clip {path}")
        chosen[name] = path
    if not chosen:
        raise ValueError(f"no 2/12 phantom positives in {manual.name}")
    return [chosen[name] for name in sorted(chosen)]


def filter_names(filter_path: Path = FILTER) -> set[str]:
    names = {Path(line.strip()).name for line in filter_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    if not names:
        raise ValueError(f"empty filter {filter_path.name}")
    return names


def negatives(
    positive_names: set[str], count: int, seed: int, filter_path: Path = FILTER, negative_dir: Path = NEGATIVE_DIR
) -> list[Path]:
    allowed = filter_names(filter_path) - positive_names
    pool = [negative_dir / name for name in sorted(allowed) if (negative_dir / name).is_file()]
    if len(pool) < count:
        raise ValueError(f"need {count} negatives in the filter, pool has {len(pool)}")
    return random.Random(seed).sample(pool, count)


def clean_answer(parsed: dict | None, violation: bool) -> dict:
    """Keep well-formed punches; the violation flag is the known label, not the model's."""
    punches = []
    if isinstance(parsed, dict) and isinstance(parsed.get("punches"), list):
        for punch in parsed["punches"]:
            if not isinstance(punch, dict):
                continue
            gap = str(punch.get("gap") or "")
            enter = as_bool(punch.get("enter"))
            if gap not in GAPS or enter is None:
                continue
            try:
                person = int(punch.get("person"))
                second = float(punch.get("t"))
            except (TypeError, ValueError):
                continue
            punches.append({"person": person, "t": second, "gap": gap, "enter": enter})
    return {"punches": punches, "violation": violation}


def label_one(
    video: Path,
    prompt: str,
    prompt_file: str,
    violation: bool,
    timeout: float,
    retries: int,
    base_url: str = BASE_URL,
    model: str = MODEL,
) -> dict:
    encoded = base64.b64encode(video.read_bytes()).decode("ascii")
    payload = video_chat(model, prompt, f"data:video/mp4;base64,{encoded}", 512)
    folder = video.parent.name
    row = {
        "label": "pos" if violation else "neg",
        "file": video.name,
        "video": folder,
        "camera": folder,
        "path": str(video.resolve()),
        "model": model,
        "base_url": base_url,
        "prompt_file": prompt_file,
        "source": folder,
        "parsed": {"punches": [], "violation": violation},
        "raw": "",
        "error": None,
        "review": "unreview",
    }
    last_error = "request failed"
    for attempt in range(retries + 1):
        try:
            body = post_json(chat_url(base_url), payload, timeout, detail_limit=1000)
        except RuntimeError as exc:
            last_error = str(exc)
            print(f"  retry {attempt + 1}: {last_error}", flush=True)
            continue
        content = first_content(body)
        if not isinstance(content, str) or not content.strip():
            last_error = "empty completion"
            continue
        parsed, error = parse_answer(content)
        row["raw"] = content
        row["parsed"] = clean_answer(parsed, violation)
        row["error"] = error
        return row
    row["error"] = last_error
    return row


_FLIPS = (
    (
        "This clip is confirmed not phantom punching. Ground truth is fixed: violation is always false. Describe only punches that are visible. Never set violation to true.",
        "This clip is confirmed phantom punching. Ground truth is fixed: violation is always true. Describe only punches that are visible. Never set violation to false.",
    ),
    (
        "enter is true only when that same person then finishes walking inbound through that same gap inside this clip.\n"
        "Do not write a punch for a person who walks out from the office toward the camera.",
        "enter is true only when that same person then finishes walking inbound through that same gap inside this clip.\n"
        "enter is false when that same person used the reader and does not finish walking inbound through that gap. They turn and walk back toward the camera, or they walk away along the lobby.\n"
        "Do not write a punch for a person who walks out from the office toward the camera.",
    ),
    (
        "Do not write a punch with enter false. At least one of these is true in this clip: nobody punches, every punch has enter true, a person walks through a gap with no green light, or a person walks away but the light never turns green. Then set violation to false. This value is not optional.",
        "This clip contains at least one punch with enter false. Set violation to true. This value is not optional.",
    ),
    (
        '{"person": 1, "t": 6.5, "gap": "right_gap", "enter": true}',
        '{"person": 1, "t": 6.5, "gap": "right_gap", "enter": false}',
    ),
    ('"violation": false', '"violation": true'),
)


def positive_prompt_from(negative: str) -> str:
    text = negative
    for old, new in _FLIPS:
        if old not in text:
            raise ValueError(f"negative prompt has no sentence to flip: {old[:80]}")
        text = text.replace(old, new, 1)
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vision_guard phantom-review", description="Label phantom review clips with llm_test")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args(argv)
    negative_prompt = NEGATIVE_PROMPT.read_text(encoding="utf-8").strip()
    positive_prompt = positive_prompt_from(negative_prompt)
    POSITIVE_PROMPT.write_text(positive_prompt + "\n", encoding="utf-8")
    positive_paths = positives()
    negative_paths = negatives({path.name for path in positive_paths}, len(positive_paths) * 3, args.seed)
    selected = [(path, True) for path in positive_paths] + [(path, False) for path in negative_paths]
    done = {
        row.get("file"): row
        for row in read_jsonl(OUT)
        if row.get("model") == MODEL and row.get("raw") and not row.get("error")
    }
    pending = [(path, violation) for path, violation in selected if path.name not in done]
    print(f"{len(selected)} clips, {len(selected) - len(pending)} reused, {len(pending)} to label", flush=True)
    order = {path.name: index for index, (path, _) in enumerate(selected)}
    rows = [done[path.name] for path, _ in selected if path.name in done]
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    with OUT.open("a", encoding="utf-8") as handle:
        for index, (path, violation) in enumerate(pending, 1):
            prompt = positive_prompt if violation else negative_prompt
            prompt_file = POSITIVE_PROMPT.name if violation else NEGATIVE_PROMPT.name
            row = label_one(path, prompt, prompt_file, violation, args.timeout, args.retries)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            punches = len((row.get("parsed") or {}).get("punches") or [])
            print(
                f"{index:3d}/{len(pending)} {'pos' if violation else 'neg'} {path.name} punches={punches} error={row['error']}",
                flush=True,
            )
            rows.append(row)
    rows.sort(key=lambda row: order.get(row.get("file"), 10**9))
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"Wrote {OUT} ({len(rows)} clips)", flush=True)
    return 0
