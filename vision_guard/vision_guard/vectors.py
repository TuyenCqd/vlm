"""Cached last-token vectors (embeddings.npz) and the saved linear head (head.npz).

An embeddings file stores names, a float32 matrix and the JSON config
(model, adapter, layer, prompt) it was made with, so a rerun can skip
finished clips and refuse vectors from another setup.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def read_npz(path: Path) -> tuple[dict[str, np.ndarray], str]:
    saved = np.load(path, allow_pickle=False)
    names = [str(name) for name in saved["names"].tolist()]
    vectors = np.asarray(saved["embeddings"], dtype=np.float32)
    return dict(zip(names, vectors)), str(saved["instruction"].item())


def load_vectors(path: Path, config: str, strict: bool = False) -> dict[str, np.ndarray]:
    """Vectors saved with ``config``. Missing file: empty. Other config: empty, or an error when strict."""
    if not path.is_file():
        return {}
    try:
        vectors, saved_config = read_npz(path)
    except (OSError, ValueError) as exc:
        if strict:
            raise
        print(f"ignore unreadable {path}: {exc}", flush=True)
        return {}
    if saved_config != config:
        if strict:
            raise ValueError(f"{path} used a different model, adapter, layer or prompt")
        print(f"ignore {path}: saved with a different model, adapter, layer or prompt", flush=True)
        return {}
    return vectors


def save_vectors(path: Path, order: list[str], vectors: dict[str, np.ndarray], config: str) -> None:
    """Write the names of ``order`` that have a vector. The rename keeps a crash from leaving half a file."""
    names = [name for name in order if name in vectors]
    stacked = np.stack([vectors[name] for name in names]).astype(np.float32)
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez(tmp, names=np.array(names), embeddings=stacked, instruction=np.array(config))
    tmp.replace(path)


def save_head(path: Path, mean: np.ndarray, std: np.ndarray, weight: np.ndarray, bias: float) -> None:
    np.savez(path, mean=mean, std=std, weight=weight, bias=np.array(bias))


def head_probs(matrix: np.ndarray, head: Path) -> np.ndarray:
    saved = np.load(head, allow_pickle=False)
    mean = np.asarray(saved["mean"], dtype=np.float64)
    std = np.asarray(saved["std"], dtype=np.float64)
    weight = np.asarray(saved["weight"], dtype=np.float64)
    bias = float(np.asarray(saved["bias"]))
    if matrix.shape[1] != weight.shape[0]:
        raise ValueError(f"embedding dim {matrix.shape[1]} != head dim {weight.shape[0]}")
    logit = ((matrix - mean) / std) @ weight + bias
    return 1.0 / (1.0 + np.exp(-logit))
