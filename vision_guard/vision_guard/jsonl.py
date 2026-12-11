"""JSONL and JSON files."""

from __future__ import annotations

import json
from pathlib import Path


def iter_jsonl(path: Path):
    """Yield (line_no, row) for each non-blank line. A bad line raises with its location."""
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                yield line_no, json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc


def read_jsonl(path: Path) -> list[dict]:
    """Every object row. A missing file is empty."""
    if not path.is_file():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            row = json.loads(line)
            if isinstance(row, dict):
                rows.append(row)
    return rows


def read_jsonl_by_file(path: Path) -> dict[str, dict]:
    """Rows keyed by their "file". Later rows win, unreadable lines are skipped (resumable logs)."""
    done: dict[str, dict] = {}
    if not path.is_file():
        return done
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(row.get("file"), str):
            done[row["file"]] = row
    return done


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def dump_json(path: Path, payload) -> None:
    """Indented UTF-8 JSON, the format of every summary file."""
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
