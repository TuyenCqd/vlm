"""Join vLLM text with the saved head on a clip list (the 02-12 run).

A clip is flagged when the text says violation or the head score is at
least 0.5. Phantom text comes from phantom-punching-v11, tailgate text from
tailgate-v8. Stage "text" calls vLLM; stage "join" reads text.jsonl and
embeddings.npz from the output folder.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..answers import extract_json, parse_violation, punches_summary
from ..jsonl import read_jsonl_by_file
from ..paths import CLIPS_0212_DIR, OUTPUTS_DIR, PHANTOM_HEAD, PHANTOM_PROMPT, TAILGATE_HEAD, TAILGATE_PROMPT
from ..vectors import head_probs, read_npz
from ..vllm import chat_url, first_content, post_json, video_chat
from .clips import link_positives, read_clip_list

HEAD_THRESHOLD = 0.5
RULE = {"rule": "head overrides only when score >= 0.5; otherwise keep text"}

TASKS = {
    "phantom": {
        "list": "phantom-punching-filter.txt",
        "out_dir": OUTPUTS_DIR / "infer-02-12-phantom",
        "positive_dir": "positive-phantom-punching",
        "prompt": PHANTOM_PROMPT,
        "model": "phantom-punching-v11",
        "head": PHANTOM_HEAD,
    },
    "tailgate": {
        "list": "tailgating-filter.txt",
        "out_dir": OUTPUTS_DIR / "infer-02-12-tailgate",
        "positive_dir": "positive-tailgating",
        "prompt": TAILGATE_PROMPT,
        "model": "tailgate-v8",
        "head": TAILGATE_HEAD,
    },
}


def score_text(rows: list[tuple[str, str, Path]], out: Path, system: str, model: str, base_url: str) -> None:
    """Append one answer per clip; clips with an answer and no error are skipped."""
    done = read_jsonl_by_file(out)
    todo = [row for row in rows if row[0] not in done or done[row[0]].get("error")]
    print(f"text {len(rows) - len(todo)} done, {len(todo)} to score, model {model}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        for index, (name, camera, path) in enumerate(todo, 1):
            payload = video_chat(model, system, path.as_uri(), 1024)
            started = time.time()
            record = {"file": name, "camera": camera}
            try:
                content = first_content(post_json(chat_url(base_url), payload, 180))
                text = content if isinstance(content, str) else ""
                predicted, error = parse_violation(text)
                record.update(raw=text or None, predicted=predicted, error=error)
                if model.startswith("phantom"):
                    record["punches"] = punches_summary(extract_json(text))
            except RuntimeError as exc:
                record.update(raw=None, predicted=None, error=str(exc), punches=None)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{index:4d}/{len(todo)} {name} pred={record.get('predicted')} {time.time() - started:.1f}s", flush=True)


def head_or_text(predicted: bool, prob: float) -> bool:
    return bool(predicted) or prob >= HEAD_THRESHOLD


def join(task: str, rows: list[tuple[str, str, Path]], out_dir: Path, clips: Path, positive_dir: Path, head: Path) -> None:
    text = read_jsonl_by_file(out_dir / "text.jsonl")
    vectors, _ = read_npz(out_dir / "embeddings.npz")
    order = [name for name, _, _ in rows]
    missing_text = [name for name in order if name not in text or not isinstance(text[name].get("predicted"), bool)]
    missing_vec = [name for name in order if name not in vectors]
    if missing_text or missing_vec:
        raise ValueError(f"incomplete {task} join: text {len(missing_text)}, vectors {len(missing_vec)}")
    matrix = np.stack([vectors[name] for name in order]).astype(np.float64)
    probs = {name: float(prob) for name, prob in zip(order, head_probs(matrix, head))}
    scored = []
    for name, camera, _ in rows:
        predicted = text[name]["predicted"]
        prob = probs[name]
        row = {
            "file": name,
            "camera": camera,
            "text": predicted,
            "prob": round(prob, 6),
            "head": prob >= HEAD_THRESHOLD,
            "violation": head_or_text(predicted, prob),
        }
        if task == "phantom":
            row["punches"] = text[name].get("punches") or ""
        scored.append(row)
    scored.sort(key=lambda row: (not row["violation"], -row["prob"]))
    link_positives(scored, clips, positive_dir)
    (positive_dir / "scores.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in scored), encoding="utf-8"
    )
    summary = {
        "clips": len(scored),
        "positive": sum(row["violation"] for row in scored),
        "head_positive": sum(row["head"] for row in scored),
        **RULE,
        "positive_dir": str(positive_dir.resolve()),
        "text_violation": sum(bool(row["text"]) for row in scored),
        "head_and_text_both_true": sum(row["head"] and row["text"] for row in scored),
        "head_true_text_false": sum(row["head"] and not row["text"] for row in scored),
        "head_false_text_true": sum((not row["head"]) and row["text"] for row in scored),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vision_guard combine", description="Score filter-list text and join it with the saved head")
    parser.add_argument("stage", choices=("text", "join"))
    parser.add_argument("--task", choices=tuple(TASKS), required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:9114/v1")
    args = parser.parse_args(argv)
    task = TASKS[args.task]
    clips = CLIPS_0212_DIR
    rows = read_clip_list(clips / task["list"], clips)
    if args.stage == "text":
        system = task["prompt"].read_text(encoding="utf-8").strip()
        score_text(rows, task["out_dir"] / "text.jsonl", system, task["model"], args.base_url)
    else:
        join(args.task, rows, task["out_dir"], clips, clips / task["positive_dir"], task["head"])
    return 0
