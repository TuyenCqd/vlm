"""K-means with k-means++ seeding and cosine silhouette, in numpy."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np


def read_names(path: Path) -> list[str]:
    names = []
    seen = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        name = raw.strip()
        if not name or name.startswith("#"):
            continue
        if name in seen:
            raise ValueError(f"duplicate name in {path}: {name}")
        seen.add(name)
        names.append(name)
    if not names:
        raise ValueError(f"no video names in {path}")
    return names


def resolve_names(names: list[str], clips: Path) -> list[tuple[str, Path]]:
    if not clips.is_dir():
        raise ValueError(f"clips directory not found: {clips}")
    rows = []
    missing = []
    for name in names:
        hits = [path for path in clips.rglob(name) if path.is_file()]
        if len(hits) != 1:
            missing.append(f"{name} ({len(hits)} hits)")
            continue
        rows.append((name, hits[0]))
    if missing:
        raise ValueError("could not resolve videos:\n" + "\n".join(missing))
    return rows


def sample_rows(rows: list[tuple[str, Path]], count: int, seed: int, keep: set[str] | None = None) -> list[tuple[str, Path]]:
    """``count`` rows at random, always including names in ``keep``. 0 or more than the list keeps all."""
    if count <= 0 or count >= len(rows):
        return rows
    kept_names = {name for name, _ in rows if keep and name in keep}
    need = count - len(kept_names)
    if need < 0:
        raise ValueError(f"{len(kept_names)} videos are already embedded, which is more than --sample {count}")
    if need == 0:
        return [row for row in rows if row[0] in kept_names]
    pool = [row for row in rows if row[0] not in kept_names]
    rng = np.random.default_rng(seed)
    picked = {pool[int(index)][0] for index in rng.choice(len(pool), size=need, replace=False)}
    chosen = kept_names | picked
    return [row for row in rows if row[0] in chosen]


def normalize(x: np.ndarray) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return x / norms


def kmeans(x: np.ndarray, k: int, seed: int, restarts: int, steps: int) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    best_labels = None
    best_inertia = None
    n = len(x)
    for _ in range(restarts):
        local = np.random.default_rng(rng.integers(0, 2**31 - 1))
        centers = np.empty((k, x.shape[1]), dtype=np.float64)
        centers[0] = x[int(local.integers(0, n))]
        closest = np.full(n, np.inf)
        for center_index in range(1, k):
            dist = np.sum((x - centers[center_index - 1]) ** 2, axis=1)
            closest = np.minimum(closest, dist)
            centers[center_index] = x[int(local.choice(n, p=closest / closest.sum()))]
        labels = np.zeros(n, dtype=np.int32)
        for _ in range(steps):
            dist = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            labels = np.argmin(dist, axis=1).astype(np.int32)
            new_centers = centers.copy()
            for cluster_id in range(k):
                members = x[labels == cluster_id]
                if len(members) == 0:
                    new_centers[cluster_id] = x[int(local.integers(0, n))]
                else:
                    new_centers[cluster_id] = members.mean(axis=0)
            if np.allclose(new_centers, centers):
                centers = new_centers
                break
            centers = new_centers
        inertia = float(np.sum((x - centers[labels]) ** 2))
        if best_inertia is None or inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    return best_labels, best_inertia


def silhouette(x: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette with cosine distance. Rows of ``x`` are unit vectors."""
    n = len(x)
    dist = 1.0 - np.clip(x @ x.T, -1.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    scores = []
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        if not np.any(same):
            continue
        a = float(dist[i, same].mean())
        b = None
        for cluster_id in np.unique(labels):
            if cluster_id == labels[i]:
                continue
            other = labels == cluster_id
            if np.any(other):
                value = float(dist[i, other].mean())
                b = value if b is None else min(b, value)
        if b is None:
            continue
        denom = max(a, b)
        scores.append(0.0 if denom == 0 else (b - a) / denom)
    if not scores:
        return -1.0
    return float(np.mean(scores))


def cluster(vectors: dict[str, np.ndarray], order: list[str], k: int, seed: int) -> dict:
    """Cluster L2-normalized vectors. k=0 sweeps 2..8 and keeps the best silhouette."""
    x = normalize(np.stack([vectors[name] for name in order]).astype(np.float64))
    sweep = []
    candidates = [k] if k else list(range(2, min(8, len(order) - 1) + 1))
    chosen = None
    for candidate in candidates:
        labels, inertia = kmeans(x, candidate, seed, restarts=10, steps=50)
        score = silhouette(x, labels)
        row = {
            "k": candidate,
            "silhouette": score,
            "inertia": inertia,
            "sizes": [int(np.sum(labels == cluster_id)) for cluster_id in range(candidate)],
        }
        sweep.append(row)
        print(f"k={candidate} silhouette={score:.4f} inertia={inertia:.2f} sizes={row['sizes']}", flush=True)
        if chosen is None or score > chosen["silhouette"]:
            chosen = {"labels": labels, **row}
    if chosen is None:
        raise RuntimeError("no k-means result")
    labels = chosen.pop("labels")
    clusters = []
    for cluster_id in range(chosen["k"]):
        members = [order[i] for i in range(len(order)) if int(labels[i]) == cluster_id]
        clusters.append({"id": cluster_id, "size": len(members), "files": members})
    return {
        "k": chosen["k"],
        "silhouette": chosen["silhouette"],
        "inertia": chosen["inertia"],
        "sweep": sweep,
        "clusters": clusters,
    }


def copy_clusters(rows: list[tuple[str, Path]], summary: dict, dest: Path) -> Path:
    by_name = {name: path for name, path in rows}
    if dest.exists():
        shutil.rmtree(dest)
    for item in summary["clusters"]:
        folder = dest / f"cluster-{item['id']}"
        folder.mkdir(parents=True)
        for name in item["files"]:
            shutil.copy2(by_name[name], folder / name)
    return dest
