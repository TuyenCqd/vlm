"""The same contract as legacy.py, served by the vision_guard package."""

from __future__ import annotations

from pathlib import Path

from vision_guard import answers, chat, jsonl, vectors, vllm
from vision_guard.data import build_eval as _build_eval
from vision_guard.data import build_train, phantom_review, punch_windows
from vision_guard.embed import cluster as _cluster
from vision_guard.embed import extract
from vision_guard.eval import phantom, tailgate
from vision_guard.head import linear, train_phantom
from vision_guard.head import vote as _vote
from vision_guard.pipeline import clips as _clips
from vision_guard.pipeline import combine, infer_head
from vision_guard.review import logic
from vision_guard.train import sft

NAME = "refactor"

# --- chat / SFT helpers ---
validate_messages_file = chat.validate_messages_file
bind_video_messages = chat.bind_video_messages
bind_image_messages = chat.bind_image_messages
check_train_paths = chat.check_train_paths
prepare_padding = chat.prepare_padding
messages_to_text = chat.messages_to_text
load_sft_dataset = chat.load_sft_dataset
make_assistant_only_collator = chat.make_assistant_only_collator
write_json = jsonl.write_json

# --- answer parsing ---
parse_violation = answers.parse_violation
parse_answer = answers.parse_answer
violation_flag = answers.violation_flag
answer_truth = answers.answer_truth
extract_json = answers.extract_json
punches_summary = answers.punches_summary
as_bool = answers.as_bool
clean_answer = phantom_review.clean_answer

# --- io ---
post_json = vllm.post_json
iter_jsonl = jsonl.iter_jsonl
read_jsonl_by_file = jsonl.read_jsonl_by_file

# --- build train data ---
build_image_labels = build_train.build_image_labels
build_clip_jsonl = build_train.build_clip_jsonl
build_tailgate_passes_video = build_train.build_tailgate_passes_video
build_phantom_punching = build_train.build_phantom_punching
TAILGATE_PASSES_SYSTEM = build_train.TAILGATE_PASSES_SYSTEM
IMAGE_SYSTEM = build_train.IMAGE_SYSTEM

# --- build eval ---
build_eval = _build_eval.build_eval
build_trained_eval = _build_eval.build_trained_eval

# --- post-punch windows ---
build_punch_windows = punch_windows.build_punch_windows

# --- phantom review labelling ---
positive_prompt_from = phantom_review.positive_prompt_from
review_positives = phantom_review.positives
review_filter_names = phantom_review.filter_names
review_negatives = phantom_review.negatives
label_one = phantom_review.label_one

# --- phantom eval ---
score_row = phantom.score_row
evaluate_phantom = phantom.evaluate

# --- tailgate eval ---
tailgate_rows = tailgate.collect_rows
needs_text = tailgate.needs_text
text_counts = tailgate.text_counts
tailgate_score_text = tailgate.score_text
tailgate_config = tailgate.tailgate_config
tailgate_fit_head = tailgate.fit_head

# --- embeddings ---
embed_config = extract.embed_config
embed_video = extract.embed_video
load_saved_vectors = vectors.load_vectors


def load_vectors_strict(path: Path, config: str) -> dict:
    return vectors.load_vectors(path, config, strict=True)


save_vectors = vectors.save_vectors
read_npz = vectors.read_npz
embed_and_cluster = extract.main

# --- clustering ---
read_names = _cluster.read_names
resolve_names = _cluster.resolve_names
sample_rows = _cluster.sample_rows
kmeans = _cluster.kmeans
silhouette = _cluster.silhouette
cluster = _cluster.cluster
copy_clusters = _cluster.copy_clusters

# --- linear head and vote ---
split = linear.split
fit_head = linear.fit
predict_head = linear.predict
head_counts = linear.counts
stack_matrix = linear.stack_matrix
head_probs = vectors.head_probs
vote = _vote.vote
clip_labels = _vote.clip_labels
vote_counts = _vote.vote_counts
train_phantom_head = train_phantom.train_phantom_head

# --- text + head join and head-only scoring ---
clip_list = _clips.read_clip_list
combine_score_text = combine.score_text
head_or_text = combine.head_or_text
link_positives = _clips.link_positives
join = combine.join
infer_filter_head = infer_head.main

# --- SFT entrypoint ---
train_parse_args = sft.parse_args
train_main = sft.main
TRAIN_DEFAULTS = {
    name: getattr(sft, name)
    for name in (
        "MAX_SEQ_LENGTH",
        "FRAME_MAX_PIXELS",
        "EPOCHS",
        "BATCH_SIZE",
        "GRAD_ACCUM",
        "LEARNING_RATE",
        "LORA_R",
        "LORA_ALPHA",
        "WARMUP_RATIO",
        "SEED",
        "GPU_ID",
        "CPU_THREADS",
    )
}

# --- review UI logic ---
FILTERS = {
    "all": logic.FILTER_ALL,
    "pending": logic.FILTER_PENDING,
    "keep": logic.FILTER_KEEP,
    "drop": logic.FILTER_DROP,
    "normal": logic.FILTER_NORMAL,
}
normalize_review = logic.normalize_review
review_ui = logic.review_ui
file_review_value = logic.file_review_value
violation_of = logic.violation_of
answer_of = logic.answer_of
parse_answer_text = answers.parse_answer_text


def _dirs(clips_dir: Path) -> logic.ClipDirs:
    return logic.ClipDirs(clips=clips_dir, positive=clips_dir / "__none__", videos=clips_dir / "__none__")


def role_filter(task: str) -> str:
    return logic.TASKS[task]["role_label"]


def display_answer(answer: dict, task: str) -> str:
    return logic.display_answer(answer, logic.TASKS[task])


def clip_location(raw: dict, clips_dir: Path) -> tuple[str, str]:
    return logic.clip_location(raw, _dirs(clips_dir))


def llm_from_rows(rows: list[dict], task: str, id_prefix: str, clips_dir: Path) -> list[dict]:
    return logic.llm_from_rows(rows, logic.TASKS[task], id_prefix, _dirs(clips_dir))


def visible_indices(samples: list[dict], filt: str, task: str) -> list[int]:
    return logic.visible_indices(samples, filt, logic.TASKS[task])


def move_index(samples: list[dict], index: int, filt: str, step: int, task: str) -> int:
    return logic.move_index(samples, index, filt, step, logic.TASKS[task])


def write_evidence(row: dict, text: str, task: str) -> None:
    logic.write_evidence(row, text, logic.TASKS[task])


def write_source_reviews(samples: list[dict], task: str) -> list[str]:
    return logic.write_source_reviews(samples, logic.TASKS[task])


def samples_from_file(path: Path, task: str, default_jsonl: Path, clips_dir: Path) -> list[dict]:
    return logic.samples_from_file(path, logic.TASKS[task], default_jsonl, _dirs(clips_dir))
