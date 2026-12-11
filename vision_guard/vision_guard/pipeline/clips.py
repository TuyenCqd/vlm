"""Clip lists (one path relative to the clips folder per line) and the positive-clip folder."""

from __future__ import annotations

from pathlib import Path


def read_clip_list(list_path: Path, clips: Path) -> list[tuple[str, str, Path]]:
    """(relative path, camera folder, absolute path) per line. Blank lines and # comments are skipped."""
    rows = []
    seen = set()
    for raw in list_path.read_text(encoding="utf-8").splitlines():
        rel = raw.strip()
        if not rel or rel.startswith("#"):
            continue
        if rel in seen:
            raise ValueError(f"duplicate in {list_path}: {rel}")
        seen.add(rel)
        path = (clips / rel).resolve()
        if not path.is_file():
            raise ValueError(f"missing video: {path}")
        rows.append((rel, Path(rel).parent.name, path))
    if not rows:
        raise ValueError(f"no videos in {list_path}")
    return rows


def link_positives(rows: list[dict], clips: Path, positive_dir: Path) -> None:
    """Replace every symlink under positive_dir with one link per row whose violation is true."""
    positive_dir.mkdir(parents=True, exist_ok=True)
    for path in positive_dir.rglob("*"):
        if path.is_symlink():
            path.unlink()
    for row in rows:
        if not row["violation"]:
            continue
        dest = positive_dir / row["file"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to((clips / row["file"]).resolve())
