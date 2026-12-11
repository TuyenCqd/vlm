"""Find clips on this machine by file name."""

from __future__ import annotations

from pathlib import Path


def index_clips(root: Path) -> dict[str, list[Path]]:
    if not root.is_dir():
        raise ValueError(f"missing {root}")
    index: dict[str, list[Path]] = {}
    for path in root.rglob("*.mp4"):
        index.setdefault(path.name, []).append(path.resolve())
    if not index:
        raise ValueError(f"no mp4 under {root}")
    return index


def resolve_clip(index: dict[str, list[Path]], filename: str, where: str, root: Path) -> Path:
    hits = index.get(filename, [])
    if not hits:
        raise ValueError(f"{where}: video not found under {root}: {filename}")
    if len(hits) > 1:
        raise ValueError(f"{where}: ambiguous video name {filename!r}: {[str(p) for p in hits]}")
    return hits[0]


def read_prompt(path: Path) -> str:
    if not path.is_file():
        raise ValueError(f"missing {path}")
    prompt = path.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"empty prompt {path}")
    return prompt
