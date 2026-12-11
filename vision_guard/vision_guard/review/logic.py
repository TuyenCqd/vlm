"""Review state without the browser: load clips from a review JSONL, filter, move, write decisions back.

A sample is one clip shown in the UI. Decisions are written into the "review"
field of the JSONL the sample came from ("keep", "remove" or "unreview").
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..answers import extract_json, parse_answer_text
from ..jsonl import read_jsonl, write_jsonl
from ..paths import CLIPS_0212_DIR, REPO_ROOT, TRAIN_DIR

FILTER_ALL = "Tất cả"
FILTER_PENDING = "Chưa review"
FILTER_KEEP = "Giữ"
FILTER_DROP = "Bỏ"
FILTER_NORMAL = "Không vi phạm"

REVIEW_PENDING = "chưa review"
REVIEW_KEEP = "giữ"
REVIEW_DROP = "bỏ"
REVIEW_UNREVIEW = "unreview"
REVIEW_CHOICES = (REVIEW_PENDING, REVIEW_KEEP, REVIEW_DROP)

PHANTOM_TYPES = ("unsure", "phantom", "enters", "no_punch", "walks_out", "guard", "easy")
TAIL_TYPES = (
    "unsure",
    "none",
    "queue_then_auth",
    "parallel_lanes",
    "sequential_turns",
    "crowd_not_in_lane",
    "single_person",
    "easy",
)
TASKS = {
    "phantom": {
        "jsonl": TRAIN_DIR / "review-phantom-punching.jsonl",
        "kept": TRAIN_DIR / "kept-phantom-punching.jsonl",
        "port": 7863,
        "title": "Review phantom punching",
        "field": "punches",
        "field_label": "Punches",
        "role": "phantom",
        "role_label": "Phantom punching",
        "types": PHANTOM_TYPES,
    },
    "tailgate": {
        "jsonl": TRAIN_DIR / "review-tailgating.jsonl",
        "kept": TRAIN_DIR / "kept-tailgating.jsonl",
        "port": 7862,
        "title": "Review tailgating",
        "field": "passes",
        "field_label": "Passes",
        "role": "tailgating",
        "role_label": "Tailgating",
        "types": TAIL_TYPES,
    },
}


@dataclass(frozen=True)
class ClipDirs:
    """Where clip_location looks for a clip that has only a file name."""

    root: Path = REPO_ROOT
    train: Path = TRAIN_DIR
    clips: Path = CLIPS_0212_DIR
    positive: Path = TRAIN_DIR / "positive"
    videos: Path = REPO_ROOT / "test_videos" / "phantom_punching_train" / "videos"
    playable: Path = TRAIN_DIR / ".playable"


def filters(task: dict) -> tuple[str, ...]:
    return (FILTER_ALL, FILTER_PENDING, FILTER_KEEP, FILTER_DROP, task["role_label"], FILTER_NORMAL)


def normalize_review(value: str) -> str:
    key = str(value or "").strip().lower()
    table = {
        "": REVIEW_UNREVIEW,
        "pending": REVIEW_UNREVIEW,
        "unreview": REVIEW_UNREVIEW,
        REVIEW_PENDING: REVIEW_UNREVIEW,
        "keep": "keep",
        REVIEW_KEEP: "keep",
        "drop": "drop",
        "remove": "drop",
        REVIEW_DROP: "drop",
    }
    return table.get(key, REVIEW_UNREVIEW)


def review_ui(value: str) -> str:
    return {REVIEW_UNREVIEW: REVIEW_PENDING, "keep": REVIEW_KEEP, "drop": REVIEW_DROP}.get(value, REVIEW_PENDING)


def file_review_value(review: str) -> str:
    if review == "keep":
        return "keep"
    if review == "drop":
        return "remove"
    return "unreview"


def pixel_format(path: Path) -> str:
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=pix_fmt", "-of", "csv=p=0", str(path)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return probe.stdout.strip()


def playable_ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0 and pixel_format(path) == "yuv420p"


def browser_video(path: str, playable: Path) -> str:
    """A yuv420p copy of the clip: Chrome plays h264 yuvj420p with a blank frame."""
    src = Path(path)
    if not src.is_file() or pixel_format(src) == "yuv420p":
        return str(src)
    playable.mkdir(exist_ok=True)
    dest = playable / f"{src.stem}-{src.stat().st_mtime_ns}.mp4"
    if playable_ready(dest):
        return str(dest)
    dest.unlink(missing_ok=True)
    tmp = dest.with_suffix(".part.mp4")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-fflags", "+genpts", "-i", str(src), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(tmp)],
            capture_output=True,
            timeout=180,
            check=True,
        )
    except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
        tmp.unlink(missing_ok=True)
        return str(src)
    if not playable_ready(tmp):
        tmp.unlink(missing_ok=True)
        return str(src)
    tmp.replace(dest)
    return str(dest)


def answer_of(raw: dict) -> dict:
    """The model answer of a row: "parsed", else the JSON inside "raw", else the row itself if it looks like one."""
    parsed = raw.get("parsed")
    if isinstance(parsed, dict) and parsed:
        return parsed
    answer = extract_json(str(raw.get("raw") or ""))
    if answer:
        return answer
    if any(key in raw for key in ("is_violation", "violation", "punches", "evidence")):
        return raw
    return {}


def violation_of(answer: dict) -> bool | None:
    if "is_violation" in answer:
        flag = str(answer.get("is_violation") or "").strip().lower()
        return True if flag == "yes" else False if flag == "no" else None
    if "violation" in answer:
        value = answer.get("violation")
        if isinstance(value, bool):
            return value
        flag = str(value).strip().lower()
        if flag in ("true", "yes"):
            return True
        if flag in ("false", "no"):
            return False
    return None


def display_answer(answer: dict, task: dict) -> str:
    """The editable text: the task's list field (or the other one), violation and violation_type."""
    key = str(task["field"])
    other = "passes" if key == "punches" else "punches"
    for name in (key, other):
        if isinstance(answer.get(name), list):
            shown = {name: answer.get(name) or [], "violation": answer.get("violation")}
            if answer.get("violation_type"):
                shown["violation_type"] = answer["violation_type"]
            return json.dumps(shown, ensure_ascii=False, indent=2)
    return str(answer.get("evidence") or "")


def existing_file(value: str, root: Path) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    return path if path.is_file() else None


def resolve_video(value: str, root: Path) -> str:
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    return str(path.resolve()) if path.exists() else str(path)


def clip_location(raw: dict, dirs: ClipDirs) -> tuple[str, str]:
    """(file name, absolute video path). Falls back to positive/<name> when nothing is found."""
    name = str(raw.get("file") or "")
    camera = str(raw.get("camera") or "")
    rel = str(raw.get("path") or "")
    video_field = str(raw.get("video") or "")
    if video_field.endswith(".mp4"):
        rel = rel or video_field
    direct = existing_file(rel, dirs.root)
    if direct is not None:
        return name or direct.name, str(direct.resolve())
    candidates: list[Path] = []
    if name:
        candidates.append(dirs.positive / name)
        candidates.extend(
            [
                dirs.clips / "camera30" / name,
                dirs.clips / "camera28" / name,
                dirs.clips / "positive-phantom-punching" / name,
            ]
        )
        if camera:
            candidates.append(dirs.videos / camera / name)
            candidates.append(dirs.train / "day-2026-11-11" / "clips" / camera / name)
        candidates.extend(
            [
                dirs.root / "test_videos" / "phantom_punching_train" / "positive" / name,
                dirs.root / "test_videos" / "phantom_punching_train" / "negative" / name,
            ]
        )
    for candidate in candidates:
        if candidate.is_file():
            return name, str(candidate.resolve())
    for folder in (dirs.clips, dirs.videos):
        if name and folder.is_dir():
            hits = [path for path in folder.glob(f"*/{name}") if path.is_file()]
            if len(hits) == 1:
                return name, str(hits[0].resolve())
    return name, str(dirs.positive / name)


def camera_of(raw: dict, root: Path) -> str:
    camera = str(raw.get("camera") or "")
    if camera:
        return camera
    folder = str(raw.get("video") or "")
    if folder and not folder.endswith(".mp4") and existing_file(folder, root) is None:
        return folder
    return ""


def llm_from_rows(rows: list[dict], task: dict, id_prefix: str, dirs: ClipDirs) -> list[dict]:
    """Samples from model-answer rows (review-*.jsonl written by the labelling scripts)."""
    samples: list[dict] = []
    for raw in rows:
        name, video_value = clip_location(raw, dirs)
        if not name:
            continue
        answer = answer_of(raw)
        violation = violation_of(answer)
        camera = camera_of(raw, dirs.root)
        sample_id = f"{id_prefix}:{camera}:{name}" if camera else f"{id_prefix}:{name}"
        samples.append(
            {
                "id": sample_id,
                "role": task["role"] if violation is True else "",
                "video": video_value,
                "source": name,
                "width": None,
                "height": None,
                "duration_s": None,
                "camera": camera,
                "label": str(raw.get("label") or ""),
                "truth": raw.get("truth"),
                "predicted": raw.get("predicted"),
                "correct": raw.get("correct"),
                "start_s": raw.get("start"),
                "peak_people": raw.get("persons"),
                "violation": violation,
                "violation_type": str(answer.get("violation_type") or ""),
                "normal_type": str(raw.get("normal_type") or "unsure"),
                "confidence": answer.get("confidence"),
                "evidence": display_answer(answer, task),
                "text": str(raw.get("raw") or ""),
                "error": raw.get("error") or "",
                "pick_reason": raw.get("model") or "",
                "review": normalize_review(str(raw.get("review") or "")),
                "note": str(raw.get("note") or ""),
                "source_path": "",
                "source_name": name,
                "source_video": camera,
            }
        )
    return samples


def is_model_row(row: dict) -> bool:
    return bool(row.get("file")) and any(key in row for key in ("raw", "evidence", "is_violation", "parsed"))


def samples_from_file(path: Path, task: dict, default_jsonl: Path, dirs: ClipDirs) -> list[dict]:
    """Model-answer rows become llm samples; other rows need a unique "id"."""
    rows = read_jsonl(path)
    if rows and any(is_model_row(row) for row in rows):
        prefix = "llm" if path.resolve() == default_jsonl.resolve() else path.stem
        samples = llm_from_rows(rows, task, prefix, dirs)
        for sample in samples:
            sample["source_path"] = str(path.resolve())
        return samples
    samples: list[dict] = []
    seen: set[str] = set()
    for raw in rows:
        sample_id = str(raw.get("id") or "")
        if not sample_id or sample_id in seen:
            continue
        seen.add(sample_id)
        samples.append(
            {
                "id": sample_id,
                "role": raw.get("role") or "",
                "video": resolve_video(str(raw.get("video") or ""), dirs.root),
                "source": raw.get("source") or raw.get("video") or "",
                "width": raw.get("width"),
                "height": raw.get("height"),
                "duration_s": raw.get("duration_s"),
                "camera": raw.get("camera") or "",
                "label": str(raw.get("label") or ""),
                "truth": raw.get("truth"),
                "predicted": raw.get("predicted"),
                "correct": raw.get("correct"),
                "start_s": raw.get("start_s"),
                "peak_people": raw.get("peak_people"),
                "violation": raw.get("violation"),
                "violation_type": raw.get("violation_type") or "",
                "normal_type": str(raw.get("normal_type") or "unsure"),
                "confidence": raw.get("confidence"),
                "evidence": str(raw.get("evidence") or ""),
                "text": str(raw.get("text") or raw.get("raw") or ""),
                "error": raw.get("error") or "",
                "pick_reason": raw.get("pick_reason") or raw.get("model") or "",
                "review": normalize_review(str(raw.get("review") or "")),
                "note": str(raw.get("note") or ""),
                "source_path": str(path.resolve()),
                "source_name": str(raw.get("file") or sample_id),
                "source_video": str(raw.get("camera") or ""),
            }
        )
    return samples


def visible_indices(samples: list[dict], filt: str, task: dict) -> list[int]:
    indices = list(range(len(samples)))
    if filt == FILTER_PENDING:
        return [i for i in indices if samples[i]["review"] == REVIEW_UNREVIEW]
    if filt == FILTER_KEEP:
        return [i for i in indices if samples[i]["review"] == "keep"]
    if filt == FILTER_DROP:
        return [i for i in indices if samples[i]["review"] == "drop"]
    if filt == task["role_label"]:
        return [i for i in indices if samples[i]["role"] == task["role"]]
    if filt == FILTER_NORMAL:
        return [i for i in indices if samples[i].get("violation") is False]
    return indices


def move_index(samples: list[dict], index: int, filt: str, step: int, task: dict) -> int:
    """Next (step 1) or previous (step -1) visible sample; stays on the last one at the edges."""
    visible = visible_indices(samples, filt, task)
    if not visible:
        return -1
    if index not in visible:
        if step >= 0:
            after = [item for item in visible if item > index]
            return after[0] if after else visible[-1]
        before = [item for item in visible if item < index]
        return before[-1] if before else visible[0]
    position = min(max(visible.index(index) + step, 0), len(visible) - 1)
    return visible[position]


def as_index(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def apply_fields(sample: dict, normal_type, note, review_value, evidence) -> None:
    chosen = str(normal_type or "").strip()
    if chosen:
        sample["normal_type"] = chosen
    sample["note"] = "" if note is None else str(note)
    sample["review"] = normalize_review(str(review_value or ""))
    sample["evidence"] = "" if evidence is None else str(evidence)


def _write_structured(parsed: dict, edited: dict, key: str) -> None:
    parsed[key] = edited[key]
    if "violation" in edited:
        parsed["violation"] = edited["violation"]
    if "violation_type" in edited:
        parsed["violation_type"] = edited["violation_type"]


def write_evidence(row: dict, text: str, task: dict) -> None:
    """Store the edited text into a source row: as structured fields when it is JSON, else as "evidence"."""
    edited = parse_answer_text(text)
    parsed = row.get("parsed")
    key = str(task["field"])
    other = "passes" if key == "punches" else "punches"
    if isinstance(edited, dict) and isinstance(parsed, dict):
        if isinstance(edited.get(key), list):
            _write_structured(parsed, edited, key)
            parsed.pop(other, None)
            row["raw"] = json.dumps(parsed, ensure_ascii=False, indent=2)
            return
        for name in ("punches", "passes"):
            if isinstance(edited.get(name), list):
                _write_structured(parsed, edited, name)
                row["raw"] = json.dumps(parsed, ensure_ascii=False, indent=2)
                return
    if "evidence" in row or not isinstance(parsed, dict):
        row["evidence"] = text
    if isinstance(parsed, dict):
        parsed["evidence"] = text
    raw = row.get("raw")
    if not isinstance(raw, str) or not raw.strip().startswith("{"):
        return
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return
    if isinstance(obj, dict):
        obj["evidence"] = text
        row["raw"] = json.dumps(obj, ensure_ascii=False, indent=2)


def write_source_reviews(samples: list[dict], task: dict, root: Path = REPO_ROOT) -> list[str]:
    """Write review and edited text back into each source JSONL. Returns the names of changed files."""
    grouped: dict[str, list[dict]] = {}
    for sample in samples:
        path = str(sample.get("source_path") or "")
        if path:
            grouped.setdefault(path, []).append(sample)
    written: list[str] = []
    for path, group in grouped.items():
        source = Path(path)
        if not source.is_file():
            continue
        wanted = {
            (str(sample.get("source_video") or ""), str(sample.get("source_name") or "")): (
                file_review_value(str(sample.get("review") or "")),
                "" if sample.get("evidence") is None else str(sample.get("evidence")),
            )
            for sample in group
        }
        rows = read_jsonl(source)
        changed = False
        for row in rows:
            key = (camera_of(row, root), str(row.get("file") or row.get("id") or ""))
            if key not in wanted:
                continue
            review_value, evidence_value = wanted[key]
            if row.get("review") != review_value:
                row["review"] = review_value
                changed = True
            if display_answer(answer_of(row), task) != evidence_value:
                write_evidence(row, evidence_value, task)
                changed = True
        if changed:
            write_jsonl(source, rows)
            written.append(source.name)
    return written


def stats_text(samples: list[dict], filt: str, index: int, task: dict) -> str:
    pending = sum(sample["review"] == REVIEW_UNREVIEW for sample in samples)
    kept = sum(sample["review"] == "keep" for sample in samples)
    dropped = sum(sample["review"] == "drop" for sample in samples)
    role = sum(sample["role"] == task["role"] for sample in samples)
    normal = sum(sample.get("violation") is False for sample in samples)
    visible = visible_indices(samples, filt, task)
    if index in visible:
        place = f"{visible.index(index) + 1}/{len(visible)}"
    elif not visible:
        place = "0/0"
    else:
        place = f"—/{len(visible)}"
    if samples and 0 <= index < len(samples):
        decision = f"**{review_ui(samples[index]['review'])}** (`{file_review_value(samples[index]['review'])}`)"
    else:
        decision = "—"
    return (
        f"Tổng **{len(samples)}** · {task['role_label']} **{role}** · không vi phạm **{normal}** · "
        f"chưa review **{pending}** · giữ **{kept}** · bỏ **{dropped}**  \n"
        f"Bộ lọc `{filt}` · vị trí **{place}** · quyết định {decision}"
    )


def meta_text(sample: dict | None) -> str:
    if sample is None:
        return "Chưa có clip trong bộ lọc này."
    lines = [f"**{sample['id']}**"]
    if sample.get("camera"):
        lines.append(f"Camera `{sample['camera']}`")
    if sample.get("label"):
        lines.append(f"Nhãn `{sample['label']}`")
    if sample.get("width") and sample.get("height"):
        lines.append(f"Kích thước `{sample['width']}×{sample['height']}`")
    if sample.get("duration_s"):
        lines.append(f"Dài `{sample['duration_s']}` giây")
    if sample.get("source"):
        lines.append(f"Nguồn `{sample['source']}`")
    if sample.get("truth") is not None or sample.get("predicted") is not None:
        lines.append(f"Truth `{sample.get('truth')}` · predicted `{sample.get('predicted')}` · đúng `{sample.get('correct')}`")
    violation = sample.get("violation")
    if violation is True:
        lines.append("VLM: **vi phạm**")
    elif violation is False:
        lines.append("VLM: **không vi phạm**")
    if sample.get("confidence") not in (None, ""):
        lines.append(f"Confidence `{sample['confidence']}`")
    if sample.get("pick_reason"):
        lines.append(f"Model `{sample['pick_reason']}`")
    if sample.get("error"):
        lines.append(f"Lỗi VLM: `{sample['error']}`")
    if sample.get("video") and not Path(sample["video"]).is_file():
        lines.append("File video không có trên đĩa.")
    return " · ".join(lines)


def resolve_server_path(text: str, dirs: ClipDirs) -> Path | None:
    raw = str(text or "").strip().strip('"').strip("'")
    if not raw:
        return None
    path = Path(raw).expanduser()
    candidates = [path] if path.is_absolute() else [dirs.train / path, dirs.root / path, Path.cwd() / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def upload_path(upload) -> Path | None:
    if upload is None:
        return None
    if isinstance(upload, (str, Path)):
        path = Path(upload)
    elif isinstance(upload, dict):
        path = Path(str(upload.get("path") or upload.get("name") or ""))
    else:
        path = Path(str(getattr(upload, "name", "") or ""))
    return path if path.is_file() else None
