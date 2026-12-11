"""Add one post-punch window per clip to the v9 train rows (the v11 data).

Full-clip rows stay as they are. A window is the same file from 1.5s before
the earliest punch to the end, with the same assistant JSON. Clips with no
punch, or whose window would start before 0.4s, are not cut.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from ..jsonl import write_jsonl
from ..paths import CLIPS_DIR, DATA_DIR

TRAIN_PATH = DATA_DIR / "train-v9.jsonl"
OUT_PATH = DATA_DIR / "train-window-v9.jsonl"
WINDOW_DIR = CLIPS_DIR / "windows"
LEAD_SECONDS = 1.5
MIN_START = 0.4
MIN_LENGTH = 2.0


def clip_duration(path: Path) -> float:
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        text=True,
    )
    return float(raw.strip())


def cut_clip(src: Path, dest: Path, start: float) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(src), "-ss", f"{start:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-an", str(dest),
        ],
        check=True,
    )


def _punches(answer: str) -> list[dict]:
    punches = json.loads(answer).get("punches") or []
    if not isinstance(punches, list):
        raise ValueError("punches is not a list")
    return punches


def build_punch_windows(train_path: Path = TRAIN_PATH, out_path: Path = OUT_PATH, window_dir: Path = WINDOW_DIR) -> dict:
    with train_path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    first_row: dict[str, dict] = {}
    for row in rows:
        first_row.setdefault(row["videos"][0], row)

    windows = []
    skipped = {"no_punch": 0, "too_early": 0, "too_short": 0}
    kinds = {"violation_true": 0, "enter_true_only": 0, "mixed_false": 0}
    for video, row in first_row.items():
        answer = row["messages"][2]["content"]
        punches = _punches(answer)
        times = [float(punch["t"]) for punch in punches if "t" in punch]
        if not times:
            skipped["no_punch"] += 1
            continue
        src = Path(video)
        duration = clip_duration(src)
        start = max(0.0, min(times) - LEAD_SECONDS)
        if start < MIN_START:
            skipped["too_early"] += 1
            continue
        if duration - start < MIN_LENGTH:
            skipped["too_short"] += 1
            continue
        dest = window_dir / f"{src.parent.name}__{src.stem}__t{start:.1f}.mp4"
        if not dest.is_file():
            cut_clip(src, dest, start)
        if json.loads(answer).get("violation") is True:
            kinds["violation_true"] += 1
        elif any(punch.get("enter") is True for punch in punches):
            kinds["enter_true_only"] += 1
        else:
            kinds["mixed_false"] += 1
        windows.append({"messages": row["messages"], "videos": [str(dest)]})

    out_rows = rows + windows
    write_jsonl(out_path, out_rows)
    return {
        "full_rows": len(rows),
        "windows": len(windows),
        "total": len(out_rows),
        "kinds": kinds,
        "skipped": skipped,
        "path": str(out_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vision_guard punch-windows",
        description=f"Append post-punch windows: {TRAIN_PATH.name} -> {OUT_PATH.name}, clips in {WINDOW_DIR}",
    )
    parser.parse_args(argv)
    print(json.dumps(build_punch_windows(), ensure_ascii=False, indent=2))
    return 0
