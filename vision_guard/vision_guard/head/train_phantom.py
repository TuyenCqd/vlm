"""Train the phantom-punching linear head on frozen v11 last-token vectors.

Seed 0 holds out 8 positives and 200 negatives, scored once at probability 0.5.
Writes summary.json, split.json and head.npz.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..paths import DATA_DIR, OUTPUTS_DIR
from ..vectors import read_npz, save_head
from .linear import SEED, THRESHOLD, counts, fit, predict, split, stack_matrix
from .vote import vote_counts

REF_NPZ = OUTPUTS_DIR / "train-v11-neighbors" / "v4-false-embeddings.npz"
NEG_NPZ = OUTPUTS_DIR / "v4-neg1876-lora-v11" / "embeddings.npz"
EVAL_POS = DATA_DIR / "eval-phantom-train.jsonl"
TRAIN_JSONL = DATA_DIR / "train-window-v9.jsonl"
OUT = OUTPUTS_DIR / "vector-head-holdout"
POSITIVES = 36
NEGATIVES = 1876


def _positives(eval_jsonl: Path) -> list[str]:
    names = []
    for raw in eval_jsonl.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        if row["truth"] is True:
            names.append(row["file"])
    if len(names) != len(set(names)):
        raise ValueError("duplicate positive files")
    return names


def train_phantom_head(
    ref_npz: Path = REF_NPZ,
    neg_npz: Path = NEG_NPZ,
    eval_jsonl: Path = EVAL_POS,
    train_jsonl: Path = TRAIN_JSONL,
    out_dir: Path = OUT,
) -> int:
    ref, ref_config = read_npz(ref_npz)
    neg, neg_config = read_npz(neg_npz)
    if ref_config != neg_config:
        raise ValueError("positive and negative vectors used different model setups")
    positives = _positives(eval_jsonl)
    missing = [name for name in positives if name not in ref]
    if missing or len(positives) != POSITIVES:
        raise ValueError(f"expected {POSITIVES} embedded positives, missing {missing[:5]}")
    negatives = sorted(neg)
    if len(negatives) != NEGATIVES:
        raise ValueError(f"expected {NEGATIVES} negatives, found {len(negatives)}")
    vectors = dict(neg)
    vectors.update(ref)
    train_pos, train_neg, test_pos, test_neg = split(positives, negatives)
    train_names = train_pos + train_neg
    test_names = test_pos + test_neg
    train_y = np.array([1] * len(train_pos) + [0] * len(train_neg))
    test_y = np.array([1] * len(test_pos) + [0] * len(test_neg))
    mean, std, weight, bias = fit(stack_matrix(train_names, vectors), train_y)
    train_prob = predict(stack_matrix(train_names, vectors), mean, std, weight, bias)
    test_prob = predict(stack_matrix(test_names, vectors), mean, std, weight, bias)
    summary = {
        "seed": SEED,
        "threshold": THRESHOLD,
        "train_clips": {"positive": len(train_pos), "negative": len(train_neg)},
        "test_clips": {"positive": len(test_pos), "negative": len(test_neg)},
        "train": counts(train_y, train_prob),
        "test": counts(test_y, test_prob),
        "vote_top5_on_test": vote_counts(test_names, test_y, vectors, ref, train_jsonl, eval_jsonl),
        "test_positives": [
            {"file": name, "prob": round(float(prob), 4)}
            for name, prob in sorted(zip(test_pos, test_prob[: len(test_pos)]), key=lambda item: -item[1])
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "split.json").write_text(
        json.dumps({"train_pos": train_pos, "train_neg": train_neg, "test_pos": test_pos, "test_neg": test_neg}, indent=2) + "\n",
        encoding="utf-8",
    )
    save_head(out_dir / "head.npz", mean, std, weight, bias)
    print(json.dumps({key: summary[key] for key in ("train", "test", "vote_top5_on_test", "test_positives")}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vision_guard train-head",
        description=f"Fit the phantom head from {REF_NPZ.parent.name} and {NEG_NPZ.parent.name}; write {OUT}",
    )
    parser.parse_args(argv)
    return train_phantom_head()
