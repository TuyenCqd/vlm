# Unsloth LoRA SFT Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline) or superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Runnable Unsloth bf16 LoRA SFT example for local Qwen3.5-4B (text-only), sample JSONL, adapter-only save.

**Architecture:** Single `trainning/main.py` loads local model via Unsloth `FastLanguageModel`, attaches LoRA, trains with TRL `SFTTrainer` on ShareGPT-style JSONL, saves PEFT adapter. No serve changes.

**Tech Stack:** Unsloth, TRL, datasets, PyTorch, transformers v5 (required by Qwen3.5)

## Global Constraints

- Base model default: `/mnt/sdg/anhlvt/Qwen3.5-4B`
- Text-only SFT; `load_in_16bit=True`, `load_in_4bit=False`
- Output: LoRA adapter only
- Do not modify `serve/start.sh` or `serve/stop.sh`
- Skip git commits unless user explicitly asks (repo root is parent `/mnt/sdg/anhlvt`)

---

### Task 1: Sample dataset + train requirements

**Files:**
- Create: `trainning/data/example_sft.jsonl`
- Create: `requirements-train.txt`
- Create: `trainning/outputs/.gitkeep` (optional)
- Modify: root `.gitignore` only if vision-guard gets its own ignore; otherwise document `trainning/outputs/` as local-only

**Interfaces:**
- Produces: JSONL lines with key `messages: list[{role, content}]`
- Produces: pip requirements for training env

- [ ] **Step 1: Write `example_sft.jsonl`** with 8 ShareGPT chat examples (VI/EN, concise guard-style assistants)

- [ ] **Step 2: Write `requirements-train.txt`**

```
unsloth
unsloth_zoo
trl
datasets
transformers>=5.0.0
accelerate
bitsandbytes
```

- [ ] **Step 3: Verify file exists**

Run: `wc -l trainning/data/example_sft.jsonl && head -1 trainning/data/example_sft.jsonl`
Expected: 8 lines; first line valid JSON with `messages`

---

### Task 2: `trainning/main.py` Unsloth SFT entrypoint

**Files:**
- Create/Overwrite: `trainning/main.py`

**Interfaces:**
- Consumes: JSONL from Task 1 (`messages` field)
- Produces: CLI `main()`; saves adapter under `--output`
- CLI: `--model`, `--data`, `--output`, `--max-seq-length`, `--max-steps`, `--per-device-train-batch-size`, `--gradient-accumulation-steps`, `--learning-rate`, `--lora-r`, `--lora-alpha`

- [ ] **Step 1: Implement `main.py`** with:
  - Early exit if model dir / data file missing
  - CUDA warning if unavailable
  - `FastLanguageModel.from_pretrained(..., load_in_16bit=True, load_in_4bit=False)`
  - `get_peft_model` with q/k/v/o + gate/up/down, r=16, alpha=16
  - Map dataset via `tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=False)` into `"text"` column
  - `SFTTrainer` + `SFTConfig` smoke defaults from spec
  - `model.save_pretrained` + `tokenizer.save_pretrained` to `--output`

- [ ] **Step 2: Syntax check**

Run: `python -m py_compile trainning/main.py`
Expected: exit 0

---

### Task 3: Install deps and smoke-run train

**Files:** none new

- [ ] **Step 1: Install training deps** into project venv (or dedicated env)

Run: `source venv/bin/activate && pip install -U unsloth unsloth_zoo trl datasets 'transformers>=5.0.0' accelerate bitsandbytes`

- [ ] **Step 2: Smoke train**

Run:
```bash
cd /mnt/sdg/anhlvt/vision-guard
source venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python trainning/main.py \
  --model /mnt/sdg/anhlvt/Qwen3.5-4B \
  --data trainning/data/example_sft.jsonl \
  --output trainning/outputs/lora-qwen35-4b \
  --max-steps 20
```

Expected: training completes; `trainning/outputs/lora-qwen35-4b/adapter_config.json` exists

- [ ] **Step 3: Confirm adapter artifacts**

Run: `ls trainning/outputs/lora-qwen35-4b/`
Expected: `adapter_config.json`, adapter weights, tokenizer files
