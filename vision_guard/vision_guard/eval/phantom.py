"""Score phantom-punching violation accuracy against a vLLM OpenAI server.

The server is the one started by serve/start.sh: the model name is the LoRA
adapter, and each clip is sent as a file:// URL under the mounted clips
directory. Accuracy is clips whose predicted violation matches truth, divided
by every clip. A reply that is not JSON counts as wrong.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..answers import parse_violation
from ..jsonl import iter_jsonl
from ..paths import DATA_DIR, OUTPUTS_DIR
from ..vllm import chat_url, post_json, video_chat

DEFAULT_DATA = DATA_DIR / "eval-phantom.jsonl"
DEFAULT_URL = "http://127.0.0.1:9113/v1"
DEFAULT_MODEL = "qwen3-vl-2b"


def _system_text(messages: list) -> str:
    system = next((turn for turn in messages if turn.get("role") == "system"), None)
    if system is None:
        raise ValueError("missing system turn")
    text = str(system.get("content") or "").strip()
    if not text:
        raise ValueError("empty system turn")
    return text


def score_row(row: dict, base_url: str, model: str, timeout: float, max_tokens: int) -> dict:
    videos = row.get("videos")
    if not isinstance(videos, list) or len(videos) != 1 or not isinstance(videos[0], str):
        raise ValueError("expected one video path")
    video = Path(videos[0])
    if not video.is_file():
        raise ValueError(f"video not found: {video}")
    truth = row.get("truth")
    if not isinstance(truth, bool):
        raise ValueError("truth must be a boolean")
    payload = video_chat(model, _system_text(row.get("messages") or []), video.resolve().as_uri(), max_tokens)
    result = {"file": row.get("file") or video.name, "video": str(video), "truth": truth}
    try:
        body = post_json(chat_url(base_url), payload, timeout)
    except RuntimeError as exc:
        result["error"] = str(exc)
        result["correct"] = False
        return result
    choices = body.get("choices") or []
    if not choices:
        result["error"] = "empty choices"
        result["correct"] = False
        return result
    content = (choices[0].get("message") or {}).get("content")
    if not isinstance(content, str):
        result["error"] = "empty completion"
        result["correct"] = False
        result["raw"] = content
        return result
    predicted, error = parse_violation(content)
    result["raw"] = content
    result["predicted"] = predicted
    result["finish_reason"] = choices[0].get("finish_reason")
    result["usage"] = body.get("usage")
    if error is not None:
        result["error"] = error
        result["correct"] = False
        return result
    result["correct"] = predicted == truth
    return result


def _ratio(hit: int, total: int) -> float | None:
    return None if total == 0 else hit / total


def evaluate(path: Path, base_url: str, model: str, timeout: float, max_tokens: int) -> tuple[dict, list[dict]]:
    """Score every row. A request failure stops the run; a reply that does not parse is a wrong answer."""
    if not path.is_file():
        raise ValueError(f"missing {path}")
    rows = []
    positive_hit = positive_total = negative_hit = negative_total = parse_fail = 0
    for line_no, row in iter_jsonl(path):
        try:
            scored = score_row(row, base_url, model, timeout, max_tokens)
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
        rows.append(scored)
        truth = scored["truth"]
        if truth:
            positive_total += 1
            positive_hit += scored["correct"]
        else:
            negative_total += 1
            negative_hit += scored["correct"]
        if scored.get("error"):
            parse_fail += 1
        line = f"{len(rows):3d} {scored['file']} truth={truth} pred={scored.get('predicted')} ok={scored['correct']}"
        if str(scored.get("error") or "").startswith(("HTTP ", "request failed")):
            print(f"{line} error={scored['error']}", flush=True)
            raise RuntimeError(scored["error"])
        print(line + (f" error={scored['error']}" if scored.get("error") else ""), flush=True)
    total = len(rows)
    correct = sum(1 for row in rows if row["correct"])
    summary = {
        "rows": total,
        "correct": correct,
        "accuracy": _ratio(correct, total),
        "positive_correct": positive_hit,
        "positive": positive_total,
        "positive_accuracy": _ratio(positive_hit, positive_total),
        "negative_correct": negative_hit,
        "negative": negative_total,
        "negative_accuracy": _ratio(negative_hit, negative_total),
        "parse_or_request_fail": parse_fail,
        "data": str(path),
        "base_url": base_url,
        "model": model,
    }
    return summary, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vision_guard eval-phantom", description="Score phantom punching on a running vLLM server")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--base-url", default=DEFAULT_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Served LoRA name from start.sh")
    parser.add_argument("--tag", required=True, help="Result name, such as v1 or v2")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR, help="Directory for <tag> summary json and per-clip jsonl")
    args = parser.parse_args(argv)
    summary, rows = evaluate(args.data, args.base_url, args.model, args.timeout, args.max_tokens)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"eval-phantom-punching-{args.tag}"
    detail_path = args.out_dir / f"{stem}.jsonl"
    summary_path = args.out_dir / f"{stem}.json"
    with detail_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary["detail"] = str(detail_path)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {summary_path}")
    return 0
