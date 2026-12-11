"""Gradio UI để review clip phantom punching hoặc tailgating trước khi train.

    python -m vision_guard review phantom    # review-phantom-punching.jsonl, cổng 7863
    python -m vision_guard review tailgate   # review-tailgating.jsonl, cổng 7862

Quyết định ghi vào trường `review` của file đang mở. Nạp lại đọc lại file trên đĩa.
Mẫu giữ xuất ra `kept-phantom-punching.jsonl` hoặc `kept-tailgating.jsonl`.
Phím tắt: ← → chuyển clip, K giữ, D bỏ, S lưu.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ..jsonl import write_jsonl
from .logic import (
    FILTER_ALL,
    REVIEW_CHOICES,
    REVIEW_PENDING,
    TASKS,
    ClipDirs,
    apply_fields,
    as_index,
    browser_video,
    file_review_value,
    filters,
    meta_text,
    move_index,
    resolve_server_path,
    review_ui,
    samples_from_file,
    stats_text,
    upload_path,
    visible_indices,
    write_source_reviews,
)

CSS = """
footer { display: none !important; }
html, body, .gradio-container, .contain { max-width: 100% !important; overflow-x: hidden !important; }
.gradio-container { padding-top: 4px !important; padding-bottom: 0 !important; }
#review-workspace {
  align-items: stretch !important;
  flex-wrap: nowrap !important;
  width: 100% !important;
  max-width: 100% !important;
  min-width: 0 !important;
  height: calc(100vh - 96px) !important;
  max-height: calc(100vh - 96px) !important;
  overflow: hidden !important;
  gap: 10px;
}
#review-media, #review-side { min-width: 0 !important; }
#review-media {
  flex: 1 1 auto !important;
  height: 100%;
  min-height: 0;
  display: flex !important;
  flex-direction: column !important;
  overflow: hidden;
  gap: 6px;
}
#review-stats, #review-stats p { margin: 0; }
#review-video {
  flex: 1 1 auto;
  min-height: 0;
  min-width: 0 !important;
  width: 100% !important;
  max-width: 100% !important;
  background: #111;
  overflow: hidden;
}
#review-video video, #review-video .video-container {
  width: 100% !important;
  max-width: 100% !important;
  min-width: 0 !important;
  max-height: calc(100vh - 280px);
  background: #111;
  object-fit: contain;
}
#nav-bar, #review-filter { flex-wrap: wrap !important; max-width: 100% !important; }
#review-side {
  flex: 0 0 420px !important;
  width: 420px !important;
  max-width: 42vw !important;
  height: 100%;
  min-height: 0;
  display: flex !important;
  flex-direction: column !important;
  overflow-x: hidden !important;
  overflow-y: auto !important;
  padding-right: 4px;
}
#review-side > *, #review-side .block, #review-side textarea {
  width: 100% !important;
  max-width: 100% !important;
  min-width: 0 !important;
  flex: 0 0 auto !important;
}
#review-side textarea { white-space: pre-wrap !important; overflow-wrap: anywhere; }
@media (max-width: 1000px) {
  #review-workspace { flex-wrap: wrap !important; height: auto !important; max-height: none !important; overflow: visible !important; }
  #review-side { flex: 1 1 100% !important; width: 100% !important; max-width: 100% !important; height: auto !important; }
}
"""

KEYS_JS = """
() => {
  if (window.__phantomReviewKeys) return;
  window.__phantomReviewKeys = true;
  document.addEventListener("keydown", (event) => {
    const target = event.target;
    if (!target) return;
    const tag = target.tagName || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable) return;
    const id = {
      ArrowLeft: "btn-prev",
      ArrowRight: "btn-next",
      k: "btn-keep",
      K: "btn-keep",
      d: "btn-drop",
      D: "btn-drop",
      s: "btn-save",
      S: "btn-save",
    }[event.key];
    if (!id) return;
    const el = document.getElementById(id);
    const button = el && (el.tagName === "BUTTON" ? el : el.querySelector("button"));
    if (!button) return;
    event.preventDefault();
    button.click();
  });
}
"""


def build_demo(task_name: str, dirs: ClipDirs = ClipDirs()):
    import gradio as gr

    task = TASKS[task_name]
    default_jsonl: Path = task["jsonl"]
    kept_path: Path = task["kept"]
    types = task["types"]

    def load(path: Path) -> list[dict]:
        return samples_from_file(path, task, default_jsonl, dirs)

    def persist(samples: list[dict]) -> list[str]:
        return write_source_reviews(samples, task, dirs.root)

    def render(samples: list[dict], index: int, filt: str, status: str):
        sample = samples[index] if samples and 0 <= index < len(samples) else None
        visible = visible_indices(samples, filt, task)
        jump = visible.index(index) + 1 if index in visible else 1
        video = browser_video(sample["video"], dirs.playable) if sample and Path(sample["video"]).is_file() else None
        normal_type = sample["normal_type"] if sample else "unsure"
        if normal_type not in types:
            normal_type = "unsure"
        return (
            samples,
            index,
            video,
            gr.update(value=normal_type),
            sample.get("evidence", "") if sample else "",
            sample.get("text", "") if sample else "",
            sample.get("note", "") if sample else "",
            review_ui(sample["review"]) if sample else REVIEW_PENDING,
            jump,
            meta_text(sample),
            stats_text(samples, filt, index, task),
            status,
        )

    def on_start():
        try:
            samples = load(default_jsonl) if default_jsonl.is_file() else []
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            return render([], -1, FILTER_ALL, f"Không nạp được dữ liệu: {exc}")
        if not samples:
            return render([], -1, FILTER_ALL, f"Chưa có clip. Kiểm tra {default_jsonl.name}.")
        missing = sum(not Path(sample["video"]).is_file() for sample in samples)
        status = f"Đã nạp {len(samples)} clip."
        if missing:
            status += f" Thiếu {missing} file video."
        return render(samples, 0, FILTER_ALL, status)

    def on_reload(samples, index, normal_type, note, review_value, evidence, filt):
        samples = list(samples or [])
        index = as_index(index)
        source = default_jsonl
        paths = {str(sample.get("source_path") or "") for sample in samples}
        paths.discard("")
        if len(paths) == 1 and Path(next(iter(paths))).is_file():
            source = Path(next(iter(paths)))
        try:
            fresh = load(source)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            return render(samples, index, filt, f"Không nạp được dữ liệu: {exc}")
        visible = visible_indices(fresh, filt, task)
        if not visible:
            return render(fresh, -1, filt, f"Đã nạp lại {len(fresh)} clip. Bộ lọc này trống.")
        kept_id = samples[index]["id"] if 0 <= index < len(samples) else ""
        new_index = next((i for i, sample in enumerate(fresh) if sample["id"] == kept_id), visible[0])
        if new_index not in visible:
            new_index = visible[0]
        return render(fresh, new_index, filt, f"Đã nạp lại {len(fresh)} clip.")

    def on_move(samples, index, normal_type, note, review_value, evidence, filt, step: int, decision: str | None):
        samples = list(samples or [])
        index = as_index(index)
        written: list[str] = []
        if 0 <= index < len(samples):
            apply_fields(samples[index], normal_type, note, review_value, evidence)
            if decision:
                samples[index]["review"] = decision
            written = persist(samples)
        previous = index
        index = move_index(samples, index, filt, step, task)
        status = ""
        if decision and written:
            status = f"Đã ghi `{file_review_value(decision)}` vào `{', '.join(written)}`."
        elif decision and index == previous and previous >= 0:
            status = "Đã cập nhật clip cuối trong bộ lọc."
        return render(samples, index, filt, status)

    def on_prev(*args):
        return on_move(*args, step=-1, decision=None)

    def on_next(*args):
        return on_move(*args, step=1, decision=None)

    def on_keep(*args):
        return on_move(*args, step=1, decision="keep")

    def on_drop(*args):
        return on_move(*args, step=1, decision="drop")

    def save_current(samples, index, normal_type, note, review_value, evidence) -> None:
        if 0 <= index < len(samples):
            apply_fields(samples[index], normal_type, note, review_value, evidence)
            persist(samples)

    def on_filter(samples, index, normal_type, note, review_value, evidence, filt):
        samples = list(samples or [])
        index = as_index(index)
        save_current(samples, index, normal_type, note, review_value, evidence)
        visible = visible_indices(samples, filt, task)
        if not visible:
            return render(samples, -1, filt, "Bộ lọc này không có clip.")
        if index not in visible:
            index = visible[0]
        return render(samples, index, filt, "")

    def on_jump(samples, index, normal_type, note, review_value, evidence, filt, jump):
        samples = list(samples or [])
        index = as_index(index)
        save_current(samples, index, normal_type, note, review_value, evidence)
        visible = visible_indices(samples, filt, task)
        if not visible:
            return render(samples, -1, filt, "Bộ lọc này không có clip.")
        position = min(max(as_index(jump) - 1, 0), len(visible) - 1)
        return render(samples, visible[position], filt, "")

    def on_save(samples, index, normal_type, note, review_value, evidence, filt):
        samples = list(samples or [])
        index = as_index(index)
        if 0 <= index < len(samples):
            apply_fields(samples[index], normal_type, note, review_value, evidence)
        if not samples:
            return render(samples, -1, filt, "Chưa có clip để lưu.")
        written = persist(samples)
        where = ", ".join(written) if written else Path(str(samples[index].get("source_path") or default_jsonl)).name
        return render(samples, index, filt, f"Đã lưu quyết định vào `{where}`.")

    def open_jsonl(path: Path | None, samples, index, filt, missing: str):
        samples = list(samples or [])
        index = as_index(index)
        if path is None:
            return render(samples, index, filt, missing)
        try:
            fresh = load(path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            return render(samples, index, filt, f"Không đọc được file: {exc}")
        if not fresh:
            return render(samples, index, filt, f"`{path.name}` không có clip.")
        return render(fresh, 0, FILTER_ALL, f"Đã nạp {len(fresh)} clip từ `{path}`.")

    def on_upload(upload, samples, index, normal_type, note, review_value, evidence, filt):
        return open_jsonl(upload_path(upload), samples, index, filt, "Chưa chọn file jsonl.")

    def on_load_path(path_text, samples, index, normal_type, note, review_value, evidence, filt):
        typed = str(path_text or "").strip()
        return open_jsonl(resolve_server_path(typed, dirs), samples, index, filt, f"Không thấy file trên server: `{typed}`.")

    def on_export(samples, index, normal_type, note, review_value, evidence, filt):
        samples = list(samples or [])
        index = as_index(index)
        save_current(samples, index, normal_type, note, review_value, evidence)
        kept = [sample for sample in samples if sample["review"] == "keep"]
        if not kept:
            return render(samples, index, filt, "Chưa có clip được giữ.")
        write_jsonl(kept_path, kept)
        return render(samples, index, filt, f"Đã xuất {len(kept)} clip vào `{kept_path.name}`.")

    try:
        shown_path = str(default_jsonl.relative_to(dirs.root))
    except ValueError:
        shown_path = str(default_jsonl)

    with gr.Blocks(title=task["title"]) as page:
        samples_state = gr.State([])
        index_state = gr.State(-1)
        with gr.Accordion("Nạp lại và hướng dẫn", open=False):
            gr.Markdown(
                f"""
Xem từng clip trong `{default_jsonl.name}`. Video nằm trong `raw-data/clips-10s-02-12/camera30/`.
{task['field_label']} và quyết định lấy từ file jsonl đang mở. Sửa JSON rồi bấm **Lưu review**.
Bấm **Nạp lại** sau khi file được ghi lại.
**Giữ và tiếp** ghi `keep`, **Bỏ và tiếp** ghi `remove` vào trường `review`. **Xuất mẫu giữ** ghi `{kept_path.name}`.
File `review-passes-manual.jsonl` không bị sửa.

Phím tắt: ← → chuyển clip, **K** giữ, **D** bỏ, **S** lưu.
                """.strip()
            )
            with gr.Row():
                reload_btn = gr.Button("Nạp lại", variant="primary")
                save_btn = gr.Button("Lưu review", elem_id="btn-save")
                export_btn = gr.Button("Xuất mẫu giữ")
        with gr.Row(elem_id="review-workspace"):
            with gr.Column(scale=3, min_width=0, elem_id="review-media"):
                stats = gr.Markdown(elem_id="review-stats")
                video = gr.Video(show_label=False, autoplay=False, elem_id="review-video")
                with gr.Row():
                    prev_btn = gr.Button("← Trước", elem_id="btn-prev")
                    keep_btn = gr.Button("Giữ và tiếp", variant="primary", elem_id="btn-keep")
                    drop_btn = gr.Button("Bỏ và tiếp", variant="stop", elem_id="btn-drop")
                    next_btn = gr.Button("Tiếp →", elem_id="btn-next")
                review = gr.Radio(
                    choices=list(REVIEW_CHOICES), value=REVIEW_PENDING, label="Quyết định hiện tại", elem_id="review-decision"
                )
                with gr.Row(elem_id="nav-bar"):
                    filt = gr.Radio(choices=list(filters(task)), value=FILTER_ALL, label="Lọc", elem_id="review-filter")
                    jump = gr.Number(label="Vị trí trong bộ lọc", value=1, precision=0, minimum=1, scale=1, min_width=120)
                    jump_btn = gr.Button("Đi tới", scale=0, min_width=96)
            with gr.Column(scale=0, min_width=0, elem_id="review-side"):
                status = gr.Markdown()
                path_box = gr.Textbox(label="Đường dẫn jsonl trên server", value=shown_path, placeholder=shown_path)
                load_path_btn = gr.Button("Nạp đường dẫn")
                upload = gr.File(label="Hoặc tải file jsonl", file_types=[".jsonl"], type="filepath")
                evidence = gr.Textbox(label=task["field_label"], lines=14, interactive=True)
                meta = gr.Markdown()
                normal_type = gr.Dropdown(label="Loại clip", choices=list(types), value="unsure")
                text = gr.Textbox(label="Câu trả lời gốc", lines=4, interactive=False)
                note = gr.Textbox(label="Ghi chú", lines=2)
        outputs = [samples_state, index_state, video, normal_type, evidence, text, note, review, jump, meta, stats, status]
        fields = [samples_state, index_state, normal_type, note, review, evidence, filt]
        page.load(on_start, outputs=outputs)
        upload.change(on_upload, [upload, *fields], outputs)
        load_path_btn.click(on_load_path, [path_box, *fields], outputs)
        path_box.submit(on_load_path, [path_box, *fields], outputs)
        reload_btn.click(on_reload, fields, outputs)
        save_btn.click(on_save, fields, outputs)
        export_btn.click(on_export, fields, outputs)
        prev_btn.click(on_prev, fields, outputs)
        next_btn.click(on_next, fields, outputs)
        keep_btn.click(on_keep, fields, outputs)
        drop_btn.click(on_drop, fields, outputs)
        filt.change(on_filter, fields, outputs)
        jump_btn.click(on_jump, [*fields, jump], outputs)
    return page


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vision_guard review", description="Review phantom punching hoặc tailgating.")
    parser.add_argument("task", choices=tuple(TASKS), help="phantom hoặc tailgate")
    args = parser.parse_args(argv)
    # /tmp/gradio is often owned by another user on this machine (mode 775).
    # Gradio reads this at import time when it copies clips into its cache.
    os.environ.setdefault("GRADIO_TEMP_DIR", str(Path.home() / ".cache" / "gradio"))
    Path(os.environ["GRADIO_TEMP_DIR"]).mkdir(parents=True, exist_ok=True)
    import gradio as gr

    dirs = ClipDirs()
    build_demo(args.task, dirs).launch(
        server_name="127.0.0.1",
        server_port=TASKS[args.task]["port"],
        inbrowser=False,
        allowed_paths=[str(dirs.root)],
        theme=gr.themes.Soft(),
        css=CSS,
        js=KEYS_JS,
        show_error=True,
        footer_links=[],
    )
    return 0
