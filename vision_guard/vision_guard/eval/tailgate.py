"""Score the tailgate LoRA (v8): vLLM text, last-token vectors, linear head.

Positives are positives-10s. Day 11 negatives are tailgating-filter.txt.
Every clip under clips-10s-12-11 is a negative and is not used to fit the head.
The head matches head/train_phantom.py: seed 0, 8 positive and 200 negative
holdout, standardize on the train split, L2 logistic, threshold 0.5.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..answers import parse_violation
from ..embed.extract import embed_config, embed_missing
from ..head.linear import counts, fit, predict, split, stack_matrix
from ..jsonl import read_jsonl_by_file
from ..paths import BASE_MODEL, CLIPS_1211_DIR, CLIPS_DIR, TAILGATE_ADAPTER, TAILGATE_OUT, TAILGATE_PROMPT, TAILGATING_DIR
from ..vectors import load_vectors, save_head
from ..vllm import chat_url, first_choice, first_content, post_json, video_chat

POSITIVES = TAILGATING_DIR / "positives-10s"
FILTER = TAILGATING_DIR / "day-2026-11-11" / "tailgating-filter.txt"
LAYER = -1


def collect_rows(
    positives_dir: Path = POSITIVES, filter_path: Path = FILTER, clips_dir: Path = CLIPS_DIR, day12_dir: Path = CLIPS_1211_DIR
) -> list[dict]:
    rows = [
        {"file": path.name, "video": str(path.resolve()), "truth": True, "group": "positive"}
        for path in sorted(positives_dir.glob("*.mp4"))
    ]
    for raw in filter_path.read_text(encoding="utf-8").splitlines():
        rel = raw.strip()
        if not rel:
            continue
        path = (clips_dir / rel).resolve()
        rows.append({"file": path.name, "video": str(path), "truth": False, "group": "day11"})
    for path in sorted(day12_dir.rglob("*.mp4")):
        if path.is_file():
            rows.append(
                {"file": path.name, "video": str(path.resolve()), "truth": False, "group": "day12", "camera": path.parent.name}
            )
    names = [row["file"] for row in rows]
    if len(names) != len(set(names)):
        raise ValueError("clip filenames are not unique across positives, day 11 and day 12")
    missing = [row["video"] for row in rows if not Path(row["video"]).is_file()]
    if missing:
        raise ValueError(f"{len(missing)} videos missing, first {missing[0]}")
    return rows


def tailgate_config(model: str, adapter: Path, system: str) -> str:
    return embed_config(model, str(adapter), LAYER, system)


def needs_text(row: dict | None) -> bool:
    """No answer yet, or the last attempt failed at the HTTP level."""
    if row is None:
        return True
    error = str(row.get("error") or "")
    return error.startswith("HTTP ") or error.startswith("request failed")


def score_text(
    rows: list[dict], out: Path, base_url: str, model: str, workers: int, timeout: float, prompt_path: Path = TAILGATE_PROMPT
) -> None:
    """Append one answer per clip to ``out``; clips already answered are skipped."""
    system = prompt_path.read_text(encoding="utf-8").strip()
    done = read_jsonl_by_file(out)
    todo = [row for row in rows if needs_text(done.get(row["file"]))]
    print(f"text {len(rows) - len(todo)} done, {len(todo)} to score", flush=True)
    if not todo:
        return
    lock = threading.Lock()
    out.parent.mkdir(parents=True, exist_ok=True)

    def one(row: dict) -> None:
        payload = video_chat(model, system, Path(row["video"]).as_uri(), 1024)
        started = time.time()
        record = {"file": row["file"], "group": row["group"], "truth": row["truth"], "video": row["video"]}
        if row.get("camera"):
            record["camera"] = row["camera"]
        try:
            body = post_json(chat_url(base_url), payload, timeout)
            content = first_content(body)
            predicted, error = parse_violation(content if isinstance(content, str) else "")
            record.update(
                raw=content if isinstance(content, str) else None,
                predicted=predicted,
                error=error,
                finish_reason=first_choice(body).get("finish_reason"),
            )
        except RuntimeError as exc:
            record.update(raw=None, predicted=None, error=str(exc))
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with lock:
            with out.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
            done[row["file"]] = record
            finished = sum(1 for item in todo if item["file"] in done and not needs_text(done[item["file"]]))
            print(f"{finished:4d}/{len(todo)} {row['file']} pred={record.get('predicted')} {time.time() - started:.1f}s", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))


def embed_paths(out_dir: Path) -> list[Path]:
    return [out_dir / "embeddings.npz", *sorted(out_dir.glob("embeddings-s[0-9].npz"))]


def merged_vectors(out_dir: Path, config: str) -> dict[str, np.ndarray]:
    vectors: dict[str, np.ndarray] = {}
    for path in embed_paths(out_dir):
        vectors.update(load_vectors(path, config))
    return vectors


def embed(
    rows: list[dict],
    out: Path,
    device: str,
    skip_paths: list[Path],
    model: str = BASE_MODEL,
    adapter: Path = TAILGATE_ADAPTER,
    prompt_path: Path = TAILGATE_PROMPT,
) -> None:
    """Embed the rows not found in ``out`` or in the other shard files."""
    system = prompt_path.read_text(encoding="utf-8").strip()
    config = tailgate_config(model, adapter, system)
    out.parent.mkdir(parents=True, exist_ok=True)
    vectors = load_vectors(out, config)
    skipped: set[str] = set()
    for path in skip_paths:
        if path.resolve() != out.resolve():
            skipped.update(load_vectors(path, config))
    order = [row["file"] for row in rows]
    todo = [(row["file"], Path(row["video"])) for row in rows if row["file"] not in vectors and row["file"] not in skipped]
    print(f"embed {len(order) - len(todo)} done, {len(todo)} to embed, {len(skipped)} skipped in other files", flush=True)
    embed_missing(todo, vectors, order, out, config, model, str(adapter), device, system, LAYER)


def text_counts(names: list[str], truth: dict[str, bool], text: dict[str, dict]) -> dict:
    hit = total = parse_fail = 0
    for name in names:
        row = text.get(name)
        total += 1
        if row is None or row.get("error") or not isinstance(row.get("predicted"), bool):
            parse_fail += 1
            continue
        if row["predicted"] == truth[name]:
            hit += 1
    return {"correct": f"{hit}/{total}", "parse_or_request_fail": parse_fail}


def fit_head(
    rows: list[dict],
    out_dir: Path = TAILGATE_OUT,
    prompt_path: Path = TAILGATE_PROMPT,
    model: str = BASE_MODEL,
    adapter: Path = TAILGATE_ADAPTER,
) -> None:
    """Fit on positives + day 11, report day 12. Writes summary.json, split.json, head.npz into out_dir."""
    system = prompt_path.read_text(encoding="utf-8").strip()
    vectors = merged_vectors(out_dir, tailgate_config(model, adapter, system))
    missing = [row["file"] for row in rows if row["file"] not in vectors]
    if missing:
        raise ValueError(f"{len(missing)} clips have no embedding, first {missing[0]}")
    text = read_jsonl_by_file(out_dir / "text.jsonl")
    labeled = [row for row in rows if row["group"] in ("positive", "day11")]
    positives = [row["file"] for row in labeled if row["truth"] is True]
    negatives = [row["file"] for row in labeled if row["truth"] is False]
    train_pos, train_neg, test_pos, test_neg = split(positives, negatives)
    train_names = train_pos + train_neg
    test_names = test_pos + test_neg
    train_y = np.array([1] * len(train_pos) + [0] * len(train_neg))
    test_y = np.array([1] * len(test_pos) + [0] * len(test_neg))
    mean, std, weight, bias = fit(stack_matrix(train_names, vectors), train_y)

    def prob(names: list[str]) -> np.ndarray:
        return predict(stack_matrix(names, vectors), mean, std, weight, bias)

    train_prob = prob(train_names)
    test_prob = prob(test_names)
    day12 = [row["file"] for row in rows if row["group"] == "day12"]
    day12_prob = prob(day12)
    day11 = [row["file"] for row in rows if row["group"] == "day11"]
    day11_prob = prob(day11)
    truth = {row["file"]: row["truth"] for row in rows}
    top = [{"file": day12[int(i)], "prob": round(float(day12_prob[int(i)]), 4)} for i in np.argsort(-day12_prob)[:15]]
    summary = {
        "seed": 0,
        "threshold": 0.5,
        "adapter": str(adapter),
        "prompt": str(prompt_path),
        "train_clips": {"positive": len(train_pos), "negative": len(train_neg)},
        "test_clips": {"positive": len(test_pos), "negative": len(test_neg)},
        "train": counts(train_y, train_prob),
        "test": counts(test_y, test_prob),
        "text": {
            "positive": text_counts(positives, truth, text),
            "day11": text_counts(day11, truth, text),
            "day12": text_counts(day12, truth, text),
            "holdout_positive": text_counts(test_pos, truth, text),
            "holdout_negative": text_counts(test_neg, truth, text),
        },
        "head_day11": counts(np.zeros(len(day11)), day11_prob),
        "head_day12": counts(np.zeros(len(day12)), day12_prob),
        "day12_max_prob": top[0] if top else None,
        "day12_top": top,
        "test_positives": [
            {"file": name, "prob": round(float(p), 4)}
            for name, p in sorted(zip(test_pos, test_prob[: len(test_pos)]), key=lambda item: -item[1])
        ],
        "train_positive_min_prob": round(float(train_prob[: len(train_pos)].min()), 4) if train_pos else None,
        "day11_max_prob": round(float(day11_prob.max()), 4) if len(day11_prob) else None,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "split.json").write_text(
        json.dumps({"train_pos": train_pos, "train_neg": train_neg, "test_pos": test_pos, "test_neg": test_neg}, indent=2) + "\n",
        encoding="utf-8",
    )
    save_head(out_dir / "head.npz", mean, std, weight, bias)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vision_guard eval-tailgate", description="Score tailgate v8 text, embeddings and a linear head")
    parser.add_argument("stage", choices=("text", "embed", "head"))
    parser.add_argument("--base-url", default="http://127.0.0.1:9114/v1")
    parser.add_argument("--model", default="tailgate-v8")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--index-start", type=int, default=0)
    parser.add_argument("--index-end", type=int, default=0)
    args = parser.parse_args(argv)
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("--shard must be in 0 .. --shards-1")
    rows = collect_rows()
    print(
        f"{len(rows)} clips "
        f"({sum(row['group'] == 'positive' for row in rows)} positive, "
        f"{sum(row['group'] == 'day11' for row in rows)} day11, "
        f"{sum(row['group'] == 'day12' for row in rows)} day12)",
        flush=True,
    )
    out_dir = TAILGATE_OUT
    if args.stage == "text":
        score_text(rows, out_dir / "text.jsonl", args.base_url, args.model, args.workers, args.timeout)
    elif args.stage == "embed":
        if args.index_end > args.index_start:
            owned = rows[args.index_start : args.index_end]
            out = out_dir / f"embeddings-s{args.shard}.npz"
            skip = [path for path in embed_paths(out_dir) if path != out]
        elif args.shards == 1:
            owned = rows
            out = out_dir / "embeddings.npz"
            skip = []
        else:
            owned = [row for index, row in enumerate(rows) if index % args.shards == args.shard]
            out = out_dir / f"embeddings-s{args.shard}.npz"
            skip = [path for path in embed_paths(out_dir) if path != out]
        print(f"shard {args.shard}/{args.shards} owns {len(owned)} clips -> {out.name}", flush=True)
        embed(owned, out, args.device, skip)
    else:
        fit_head(rows)
    return 0
