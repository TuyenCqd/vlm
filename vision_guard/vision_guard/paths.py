"""Default locations. Every path points into trainning/ so outputs land where the old scripts wrote them.

Set VISION_GUARD_ROOT to the repo checkout (the folder that holds trainning/)
when the package is not run from this repo.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("VISION_GUARD_ROOT", Path(__file__).resolve().parents[2]))
TRAIN_DIR = REPO_ROOT / "trainning"
RAW_DIR = TRAIN_DIR / "raw-data"
DATA_DIR = TRAIN_DIR / "data"
OUTPUTS_DIR = TRAIN_DIR / "outputs"
PROMPTS_DIR = TRAIN_DIR / "prompts"

BASE_MODEL = "/mnt/sdh1/tienpq/projects/qwen/models/Qwen3-VL-2B-Instruct"

PHANTOM_PROMPT = PROMPTS_DIR / "phantom-punching-system.txt"
TAILGATE_PROMPT = PROMPTS_DIR / "tailgating-system.txt"
NEGATIVE_PROMPT = PROMPTS_DIR / "negative_promt.txt"
POSITIVE_PROMPT = PROMPTS_DIR / "positive_promt.txt"

CLIPS_DIR = RAW_DIR / "clips-10s"
CLIPS_1211_DIR = RAW_DIR / "clips-10s-12-11"
CLIPS_0212_DIR = RAW_DIR / "clips-10s-02-12"
TAILGATING_DIR = RAW_DIR / "training-tail-gating"

PHANTOM_ADAPTER = OUTPUTS_DIR / "lora-qwen3vl-2b-phantom-punching-v11"
TAILGATE_ADAPTER = OUTPUTS_DIR / "lora-qwen3vl-2b-tailgate-v8"
PHANTOM_HEAD = OUTPUTS_DIR / "vector-head-holdout" / "head.npz"
TAILGATE_OUT = OUTPUTS_DIR / "tailgate-v8"
TAILGATE_HEAD = TAILGATE_OUT / "head.npz"
