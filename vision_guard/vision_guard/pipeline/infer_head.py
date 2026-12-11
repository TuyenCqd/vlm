"""Embed a clip list with a frozen LoRA and score it with a saved linear head (no refit).

A clip is positive only when its probability is at least 0.5. Embeddings are
saved after every clip so a rerun continues from the last file.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "32")
os.environ.setdefault("MKL_NUM_THREADS", "32")

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from ..embed.extract import embed_config, embed_missing  # noqa: E402
from ..paths import BASE_MODEL  # noqa: E402
from ..vectors import head_probs, load_vectors  # noqa: E402
from .clips import link_positives, read_clip_list  # noqa: E402

THRESHOLD = 0.5


def main(argv: list[str] | None = None) -> int:
    import torch

    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    parser = argparse.ArgumentParser(
        prog="vision_guard infer-head", description="Score a filter list with a frozen LoRA embedding and a saved head"
    )
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--positive-dir", type=Path, required=True)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args(argv)

    system = args.prompt.read_text(encoding="utf-8").strip()
    config = embed_config(args.model, str(args.adapter.resolve()), -1, system)
    rows = read_clip_list(args.list, args.clips)
    order = [rel for rel, _, _ in rows]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    embed_path = args.out_dir / "embeddings.npz"
    vectors = load_vectors(embed_path, config, strict=True)
    todo = [(rel, path) for rel, _, path in rows if rel not in vectors]
    print(f"{len(rows)} clips, {len(rows) - len(todo)} embedded, {len(todo)} to embed", flush=True)
    embed_missing(todo, vectors, order, embed_path, config, args.model, str(args.adapter), args.device, system, -1)

    matrix = np.stack([vectors[rel] for rel in order]).astype(np.float64)
    probs = head_probs(matrix, args.head)
    scored = [
        {"file": rel, "prob": round(float(prob), 6), "violation": bool(prob >= THRESHOLD)}
        for rel, prob in sorted(zip(order, probs), key=lambda item: -item[1])
    ]
    link_positives(scored, args.clips, args.positive_dir)
    (args.positive_dir / "scores.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in scored), encoding="utf-8"
    )
    summary = {
        "clips": len(scored),
        "threshold": THRESHOLD,
        "positive": sum(row["violation"] for row in scored),
        "prob_max": scored[0]["prob"] if scored else None,
        "prob_max_file": scored[0]["file"] if scored else None,
        "adapter": str(args.adapter.resolve()),
        "prompt": str(args.prompt.resolve()),
        "head": str(args.head.resolve()),
        "embeddings": str(embed_path),
        "positive_dir": str(args.positive_dir.resolve()),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0
