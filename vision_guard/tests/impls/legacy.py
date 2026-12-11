"""The test contract served by the original scripts in trainning/.

The scripts read module-level path constants, so each wrapper points those
constants at the test directories for the duration of one call.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

TRAINNING = Path(__file__).resolve().parents[3] / "trainning"
if str(TRAINNING) not in sys.path:
    sys.path.insert(0, str(TRAINNING))

import build_data  # noqa: E402
import build_eval as _build_eval  # noqa: E402
import build_phantom_review  # noqa: E402
import build_punch_windows as _windows  # noqa: E402
import cluster_v4_false  # noqa: E402
import combine_filter  # noqa: E402
import embed_lora_clusters  # noqa: E402
import eval_phantom  # noqa: E402
import eval_tailgate_v8  # noqa: E402
import infer_filter_head as _infer  # noqa: E402
import main as train_script  # noqa: E402
import neighbors_v11  # noqa: E402
import review  # noqa: E402
import train_vector_head  # noqa: E402
import utils  # noqa: E402
import vote_neg1876  # noqa: E402

NAME = "legacy"


@contextlib.contextmanager
def patched(module, **attrs):
    old = {key: getattr(module, key) for key in attrs}
    for key, value in attrs.items():
        setattr(module, key, value)
    try:
        yield
    finally:
        for key, value in old.items():
            setattr(module, key, value)


@contextlib.contextmanager
def argv(args: list[str]):
    old = sys.argv
    sys.argv = ["prog", *args]
    try:
        yield
    finally:
        sys.argv = old


# --- chat / SFT helpers (utils.py) ---
validate_messages_file = utils.validate_messages_file
bind_video_messages = utils.bind_video_messages
bind_image_messages = utils.bind_image_messages
check_train_paths = utils.check_train_paths
prepare_padding = utils.prepare_padding
messages_to_text = utils.messages_to_text
load_sft_dataset = utils.load_sft_dataset
make_assistant_only_collator = utils.make_assistant_only_collator
write_json = utils.write_json

# --- answer parsing ---
parse_violation = eval_phantom._parse_violation
parse_answer = build_phantom_review.parse_answer
violation_flag = build_data._violation_flag
answer_truth = _build_eval._truth
extract_json = neighbors_v11._parse
punches_summary = neighbors_v11._punches
as_bool = build_phantom_review.as_bool
clean_answer = build_phantom_review.clean_answer

# --- io ---
post_json = eval_phantom._post_json
iter_jsonl = build_data._read_jsonl
read_jsonl_by_file = combine_filter._read_jsonl


# --- build train data (build_data.py) ---
def _train_out(out_path: Path) -> Path:
    assert out_path.name == "train.jsonl", "legacy build_data always writes <out_dir>/train.jsonl"
    return out_path.parent


def build_image_labels(labels_dir: Path, frames_root: Path, out_path: Path) -> dict:
    with patched(build_data, LABELS_DIR=labels_dir, FRAMES_ROOT=frames_root, OUT_DIR=_train_out(out_path)):
        return build_data.build()


def build_clip_jsonl(src: Path, raw_dir: Path, out_path: Path) -> dict:
    with patched(build_data, RAW_DIR=raw_dir, OUT_DIR=_train_out(out_path)):
        return build_data.build_clip_jsonl(src)


def build_tailgate_passes_video(tailgating_dir: Path, out_path: Path) -> dict:
    with patched(build_data, TAILGATING_DIR=tailgating_dir, OUT_DIR=_train_out(out_path)):
        return build_data.build_tailgate_passes_video()


def build_phantom_punching(src: Path, clips_dir: Path, prompt_path: Path, out_path: Path) -> dict:
    with patched(build_data, CLIPS_DIR=clips_dir, PHANTOM_PROMPT_PATH=prompt_path, OUT_DIR=_train_out(out_path)):
        return build_data.build_phantom_punching(src)


TAILGATE_PASSES_SYSTEM = build_data.TAILGATE_PASSES_SYSTEM
IMAGE_SYSTEM = build_data.SYSTEM


# --- build eval (build_eval.py) ---
def build_eval(src: Path, out: Path, clips_dir: Path, prompt_path: Path) -> dict:
    with patched(build_data, CLIPS_DIR=clips_dir), patched(
        _build_eval, CLIPS_DIR=clips_dir, PHANTOM_PROMPT_PATH=prompt_path
    ):
        return _build_eval.build_eval(src, out)


def build_trained_eval(src: Path, out: Path, clips_dir: Path, prompt_path: Path) -> dict:
    with patched(build_data, CLIPS_DIR=clips_dir), patched(
        _build_eval, CLIPS_DIR=clips_dir, PHANTOM_PROMPT_PATH=prompt_path
    ):
        return _build_eval.build_trained_eval(src, out)


# --- post-punch windows (build_punch_windows.py) ---
def build_punch_windows(train_path: Path, out_path: Path, window_dir: Path) -> dict:
    if hasattr(_windows, "build_windows"):
        return _windows.build_windows(train_path, out_path, window_dir)
    buffer = io.StringIO()
    with patched(_windows, TRAIN_PATH=train_path, OUT_PATH=out_path, WINDOW_DIR=window_dir):
        with contextlib.redirect_stdout(buffer):
            _windows.main()
    return json.loads(buffer.getvalue())


# --- phantom review labelling (build_phantom_review.py) ---
positive_prompt_from = build_phantom_review.positive_prompt_from


def review_positives(manual: Path, negative_dir: Path) -> list[Path]:
    with patched(build_phantom_review, MANUAL=manual, NEGATIVE_DIR=negative_dir):
        return build_phantom_review.positives()


def review_filter_names(filter_path: Path) -> set[str]:
    with patched(build_phantom_review, FILTER=filter_path):
        return build_phantom_review.filter_names()


def review_negatives(positive_names: set[str], count: int, seed: int, filter_path: Path, negative_dir: Path) -> list[Path]:
    with patched(build_phantom_review, FILTER=filter_path, NEGATIVE_DIR=negative_dir):
        return build_phantom_review.negatives(positive_names, count, seed)


def label_one(video, prompt, prompt_file, violation, timeout, retries, base_url, model) -> dict:
    with patched(build_phantom_review, BASE_URL=base_url, MODEL=model):
        return build_phantom_review.label_one(video, prompt, prompt_file, violation, timeout, retries)


# --- phantom eval (eval_phantom.py) ---
score_row = eval_phantom._score_row
evaluate_phantom = eval_phantom.evaluate


# --- tailgate eval (eval_tailgate_v8.py) ---
def tailgate_rows(positives_dir: Path, filter_path: Path, clips_dir: Path, day12_dir: Path) -> list[dict]:
    with patched(eval_tailgate_v8, POSITIVES=positives_dir, FILTER=filter_path, CLIPS=clips_dir, DAY12=day12_dir):
        return eval_tailgate_v8._rows()


needs_text = eval_tailgate_v8._needs_text
text_counts = eval_tailgate_v8._text_counts


def tailgate_score_text(rows, out, base_url, model, workers, timeout, prompt_path) -> None:
    with patched(eval_tailgate_v8, PROMPT=prompt_path):
        eval_tailgate_v8.score_text(rows, out, base_url, model, workers, timeout)


def tailgate_config(model: str, adapter: Path, system: str) -> str:
    with patched(eval_tailgate_v8, DEFAULT_MODEL=model, ADAPTER=adapter):
        return eval_tailgate_v8._config(system)


def tailgate_fit_head(rows, out_dir: Path, prompt_path: Path, model: str, adapter: Path) -> None:
    with patched(eval_tailgate_v8, OUT=out_dir, PROMPT=prompt_path, DEFAULT_MODEL=model, ADAPTER=adapter):
        eval_tailgate_v8.fit_head(rows, out_dir / "text.jsonl", out_dir / "embeddings.npz")


# --- embeddings ---
def embed_config(model: str, adapter: str, layer: int, prompt: str) -> str:
    return embed_lora_clusters._config(argparse.Namespace(model=model, adapter=adapter, layer=layer), prompt)


embed_video = embed_lora_clusters._embed_video
load_saved_vectors = embed_lora_clusters._load_saved
load_vectors_strict = _infer._load_vectors
save_vectors = _infer._save_vectors
read_npz = vote_neg1876._npz


def embed_and_cluster(args: list[str]) -> int:
    with argv(args):
        return embed_lora_clusters.main()


# --- clustering (cluster_v4_false.py) ---
read_names = cluster_v4_false._read_names
resolve_names = cluster_v4_false._resolve
sample_rows = cluster_v4_false._sample
kmeans = cluster_v4_false._kmeans
silhouette = cluster_v4_false._silhouette
cluster = cluster_v4_false.cluster
copy_clusters = cluster_v4_false.copy_clusters

# --- linear head and vote ---
split = train_vector_head._split
fit_head = train_vector_head._fit
predict_head = train_vector_head._predict
head_counts = train_vector_head._counts
stack_matrix = train_vector_head._matrix
head_probs = _infer._predict
vote = vote_neg1876._vote
clip_labels = neighbors_v11._labels


def vote_counts(names, y, vectors, ref, train_jsonl: Path, eval_jsonl: Path) -> dict:
    with patched(train_vector_head, TRAIN_JSONL=train_jsonl, EVAL_POS=eval_jsonl):
        return train_vector_head._vote_counts(names, y, vectors, ref)


def train_phantom_head(ref_npz: Path, neg_npz: Path, eval_jsonl: Path, train_jsonl: Path, out_dir: Path) -> int:
    buffer = io.StringIO()
    with patched(
        train_vector_head, REF_NPZ=ref_npz, NEG_NPZ=neg_npz, EVAL_POS=eval_jsonl, TRAIN_JSONL=train_jsonl, OUT=out_dir
    ), contextlib.redirect_stdout(buffer):
        return train_vector_head.main()


# --- text + head join (combine_filter.py) and head-only scoring (infer_filter_head.py) ---
clip_list = combine_filter._clips
combine_score_text = combine_filter.score_text
head_or_text = combine_filter._positive
link_positives = combine_filter._link


def join(task: str, rows, out_dir: Path, clips: Path, positive_dir: Path, head: Path) -> None:
    fn = combine_filter.join_phantom if task == "phantom" else combine_filter.join_tailgate
    fn(rows, out_dir, clips, positive_dir, head)


def infer_filter_head(args: list[str]) -> int:
    with argv(args):
        return _infer.main()


# --- SFT entrypoint (main.py) ---
def train_parse_args(args: list[str]) -> argparse.Namespace:
    with argv(args):
        return train_script.parse_args()


def train_main(args: list[str]) -> int:
    with argv(args):
        return train_script.main()


TRAIN_DEFAULTS = {
    "MAX_SEQ_LENGTH": train_script.MAX_SEQ_LENGTH,
    "FRAME_MAX_PIXELS": train_script.FRAME_MAX_PIXELS,
    "EPOCHS": train_script.EPOCHS,
    "BATCH_SIZE": train_script.BATCH_SIZE,
    "GRAD_ACCUM": train_script.GRAD_ACCUM,
    "LEARNING_RATE": train_script.LEARNING_RATE,
    "LORA_R": train_script.LORA_R,
    "LORA_ALPHA": train_script.LORA_ALPHA,
    "WARMUP_RATIO": train_script.WARMUP_RATIO,
    "SEED": train_script.SEED,
    "GPU_ID": train_script.GPU_ID,
    "CPU_THREADS": train_script.CPU_THREADS,
}


# --- review UI logic (review.py) ---
FILTERS = {
    "all": review.FILTER_ALL,
    "pending": review.FILTER_PENDING,
    "keep": review.FILTER_KEEP,
    "drop": review.FILTER_DROP,
    "normal": review.FILTER_NORMAL,
}
normalize_review = review.normalize_review
review_ui = review.review_ui
file_review_value = review.file_review_value
violation_of = review.violation_of
answer_of = review.answer_of
parse_answer_text = review.parse_answer_text


def role_filter(task: str) -> str:
    return review.TASKS[task]["role_label"]


@contextlib.contextmanager
def _task(task: str, clips_dir: Path | None = None, jsonl: Path | None = None):
    review.select_task(task)
    extra = {}
    if clips_dir is not None:
        extra.update(CLIPS=clips_dir, POSITIVE=clips_dir / "__none__", VIDEOS=clips_dir / "__none__")
    if jsonl is not None:
        extra.update(DEFAULT_JSONL=jsonl)
    try:
        with patched(review, **extra):
            yield
    finally:
        review.select_task("phantom")


def display_answer(answer: dict, task: str) -> str:
    with _task(task):
        return review.display_answer(answer)


def clip_location(raw: dict, clips_dir: Path) -> tuple[str, str]:
    with _task("phantom", clips_dir):
        return review.clip_location(raw)


def llm_from_rows(rows: list[dict], task: str, id_prefix: str, clips_dir: Path) -> list[dict]:
    with _task(task, clips_dir):
        return review.llm_from_rows(rows, id_prefix)


def visible_indices(samples: list[dict], filt: str, task: str) -> list[int]:
    with _task(task):
        return review.visible_indices(samples, filt)


def move_index(samples: list[dict], index: int, filt: str, step: int, task: str) -> int:
    with _task(task):
        return review.move_index(samples, index, filt, step)


def write_evidence(row: dict, text: str, task: str) -> None:
    with _task(task):
        review.write_evidence(row, text)


def write_source_reviews(samples: list[dict], task: str) -> list[str]:
    with _task(task):
        return review.write_source_reviews(samples)


def samples_from_file(path: Path, task: str, default_jsonl: Path, clips_dir: Path) -> list[dict]:
    with _task(task, clips_dir, default_jsonl):
        return review.samples_from_file(path)
