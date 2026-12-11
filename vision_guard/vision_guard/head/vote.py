"""Top-k cosine vote against the labelled training clips (the step before the linear head)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..answers import extract_json, punches_summary
from .linear import confusion

K = 5
GALLERY_SIZE = 168


def vote(sims: np.ndarray, labels: np.ndarray) -> tuple[bool, float, float, float]:
    """(positive?, margin, positive weight, negative weight). Negative cosines count as 0."""
    weights = np.maximum(sims, 0.0)
    pos = float(weights[labels].sum())
    neg = float(weights[~labels].sum())
    total = pos + neg
    margin = 0.0 if total == 0 else abs(pos - neg) / total
    return pos >= neg, margin, pos, neg


def clip_labels(train: Path, evalset: Path) -> dict[str, dict]:
    """Label per clip name from the train JSONL, then the eval set. Post-punch windows are skipped."""
    labels: dict[str, dict] = {}
    for source, path in (("train", train), ("eval", evalset)):
        for raw in path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            video = Path(row["videos"][0])
            if video.parent.name == "windows":
                continue
            reply = extract_json(row["messages"][-1]["content"])
            violation = row["truth"] if "truth" in row else reply["violation"]
            name = video.name
            if name not in labels:
                labels[name] = {"violation": violation, "punches": punches_summary(reply), "in_train": False, "conflict": False}
            elif labels[name]["violation"] != violation:
                labels[name]["conflict"] = True
            if source == "train":
                labels[name]["in_train"] = True
    return labels


def vote_counts(
    names: list[str],
    y: np.ndarray,
    vectors: dict[str, np.ndarray],
    ref: dict[str, np.ndarray],
    train_jsonl: Path,
    eval_jsonl: Path,
    k: int = K,
) -> dict:
    """Score ``names`` by top-k vote over the training clips in ``ref``, centered on the mean of ``ref``."""
    labels = clip_labels(train_jsonl, eval_jsonl)
    gallery = [name for name in ref if labels.get(name, {}).get("in_train")]
    if len(gallery) != GALLERY_SIZE:
        raise ValueError(f"expected {GALLERY_SIZE} gallery clips, found {len(gallery)}")
    mean = np.mean([ref[name] for name in ref], axis=0)

    def centered(name: str) -> np.ndarray:
        vector = vectors[name].astype(np.float64) - mean
        return vector / max(float(np.linalg.norm(vector)), 1e-12)

    gallery_x = np.stack([centered(name) for name in gallery])
    gallery_y = np.array([labels[name]["violation"] for name in gallery])
    pred = []
    for name in names:
        sims = gallery_x @ centered(name)
        if name in gallery:
            sims = sims.copy()
            sims[gallery.index(name)] = -1e9
        nearest = np.argsort(-sims)[:k]
        guess, _, _, _ = vote(sims[nearest], gallery_y[nearest])
        pred.append(guess)
    return confusion(y, np.array(pred))
