# Unsloth LoRA SFT for Qwen3.5-4B (text-only)

**Date:** 2026-10-30  
**Status:** Approved design  
**Scope:** Example training pipeline under `trainning/`; LoRA adapter only

## Goal

Provide a minimal, runnable Unsloth + TRL SFT example that fine-tunes **text-only** LoRA adapters on the local **Qwen3.5-4B** base model used by vision-guard serve, with a small sample JSONL dataset so the user can replace data later.

## Decisions

| Item | Choice |
|------|--------|
| Base model | `/mnt/sdg/anhlvt/Qwen3.5-4B` |
| Task | Text-only chat / instruction SFT (not vision) |
| Dataset | Create example JSONL first under `trainning/data/` |
| Output | LoRA adapter only (no merge) |
| Layout | Single entrypoint `trainning/main.py` |
| Serve integration | Deferred — do **not** change `serve/start.sh` in this work |

## Layout

```
trainning/
  main.py                 # Unsloth LoRA SFT entrypoint
  data/
    example_sft.jsonl     # small ShareGPT-style chat samples
  outputs/                # LoRA adapter after train (gitignored)
requirements-train.txt    # training deps (separate from serve/vLLM)
docs/superpowers/specs/
  2026-10-30-unsloth-lora-sft-design.md
```

- Default train on **one** GPU (L40 ~46GB; Qwen3.5-4B bf16 LoRA ~10GB per Unsloth).
- No multi-GPU / DeepSpeed in this example.

## Data format

Each line of `example_sft.jsonl` is a ShareGPT-style chat object:

```json
{"messages":[
  {"role":"system","content":"..."},
  {"role":"user","content":"..."},
  {"role":"assistant","content":"..."}
]}
```

- ~5–10 synthetic examples (VI/EN), short assistant replies in a “guard / concise” style.
- `main.py` uses the model tokenizer chat template when preparing SFT text.
- User replaces or extends this file with real data later; same schema.

## Training flow (`main.py`)

1. Parse CLI: `--model`, `--data`, `--output`, `--max-steps`, `--seq-len`, batch / LR knobs.
2. Load with Unsloth `FastLanguageModel.from_pretrained`:
   - `load_in_16bit=True` (bf16 LoRA)
   - `load_in_4bit=False` (QLoRA not recommended for Qwen3.5 per Unsloth)
   - `full_finetuning=False`
3. Attach LoRA via `FastLanguageModel.get_peft_model`:
   - `r=16`, `lora_alpha=16`, `lora_dropout=0`, `bias="none"`
   - targets: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
   - `use_gradient_checkpointing="unsloth"`
4. Load JSONL with Hugging Face `datasets` → TRL `SFTTrainer` + `SFTConfig`.
5. Save **adapter only**: `model.save_pretrained(output)` and `tokenizer.save_pretrained(output)`.

### Smoke defaults

| Hyperparam | Default |
|------------|---------|
| `max_seq_length` | 2048 |
| `max_steps` | 20 |
| `per_device_train_batch_size` | 2 |
| `gradient_accumulation_steps` | 4 |
| `learning_rate` | 2e-4 |
| `optim` | `adamw_8bit` |

### CLI example

```bash
python trainning/main.py \
  --model /mnt/sdg/anhlvt/Qwen3.5-4B \
  --data trainning/data/example_sft.jsonl \
  --output trainning/outputs/lora-qwen35-4b
```

## Error handling

- Exit early if model directory or data file is missing.
- Warn clearly if CUDA is unavailable.
- No auto-merge to full weights.
- No writes under `serve/`.

## Out of scope

- Vision / multimodal SFT
- Multi-GPU training
- Eval harness, W&B / experiment tracking
- Merging LoRA into a new full checkpoint
- Wiring LoRA into `serve/start.sh` / vLLM (explicitly deferred)

## Success criteria

- `python trainning/main.py` with defaults completes a short smoke run on one L40.
- `trainning/outputs/...` contains a loadable PEFT adapter (e.g. `adapter_config.json` + weights).
- Example JSONL documents the expected schema for real data.
- `serve/` unchanged.
