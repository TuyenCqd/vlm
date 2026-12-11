"""Unsloth bf16 LoRA SFT for local Qwen3-VL (adapter only).

The vision tower stays loaded and frozen so the adapter still matches the full
VLM. Loss is applied only to assistant turns. Rows may be text-only, a list of
frames ("images") or one clip ("videos"); vision rows are tokenized in the
collator from chat.make_assistant_only_collator.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from ..chat import (
    ASSISTANT_PART,
    USER_PART,
    check_train_paths,
    ensure_video_decode_backend,
    load_sft_dataset,
    make_assistant_only_collator,
    prepare_padding,
    validate_messages_file,
)
from ..jsonl import write_json
from ..paths import BASE_MODEL, DATA_DIR, OUTPUTS_DIR

# One 1080p frame is ~2040 vision tokens. A 22-frame clip is ~45k tokens;
# truncating that drops image pads while the pixels stay, and the processor
# rejects the batch. FRAME_MAX_PIXELS caps each frame so 22 frames plus the
# prompt fit in MAX_SEQ_LENGTH. The box has 96 cores and no swap: 4 threads,
# no dataloader workers.
MAX_SEQ_LENGTH = 49152
FRAME_MAX_PIXELS = 520 * 32 * 32
EPOCHS = 3
# Batch 4 x accum 2 = effective batch 8, with room for a 22-frame clip.
BATCH_SIZE = 4
GRAD_ACCUM = 2
CPU_THREADS = 4
GPU_ID = "1"
LEARNING_RATE = 2e-4
LORA_R = 16
LORA_ALPHA = 16
WARMUP_RATIO = 0.05
SEED = 3407

DEFAULT_DATA = DATA_DIR / "train.jsonl"
DEFAULT_OUTPUT = OUTPUTS_DIR / "lora-qwen3vl-2b-tailgate-v5"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="vision_guard train",
        description="Unsloth LoRA SFT (Qwen3-VL, text, frames or video)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", default=BASE_MODEL, help="Local base model directory")
    p.add_argument("--data", default=str(DEFAULT_DATA), help="Train JSONL with a messages field")
    p.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Directory for the LoRA adapter, tokenizer, and trainer checkpoints",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_path = Path(args.model)
    data_path = Path(args.data)
    output_path = Path(args.output)

    try:
        check_train_paths(model_path, data_path)
        train_count = validate_messages_file(data_path)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    # Unsloth must be imported before trl / transformers / peft so its patches apply.
    import unsloth  # noqa: F401
    import torch
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel
    from unsloth.chat_templates import train_on_responses_only

    if not torch.cuda.is_available():
        print("ERROR: CUDA is required to train.", file=sys.stderr)
        return 1
    if not torch.cuda.is_bf16_supported():
        print("ERROR: this GPU has no bfloat16; training runs in bf16.", file=sys.stderr)
        return 1

    torch.set_num_threads(CPU_THREADS)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    set_seed(SEED)
    print(f"Loading model from {model_path} across cuda:{GPU_ID}")
    # "unsloth_balanced" splits layers by free memory. "unsloth" would keep the
    # whole model on the emptier card, which already OOMs on the forward.
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=str(model_path),
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        load_in_16bit=True,
        full_finetuning=False,
        device_map="unsloth_balanced",
    )
    prepare_padding(tokenizer)

    # Leave target_modules unset so Unsloth attaches LoRA to language attention
    # and MLP linears and skips fused kernels.
    model = FastVisionModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0,
        bias="none",
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
        use_rslora=False,
    )
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    try:
        train_dataset = load_sft_dataset(data_path, tokenizer)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    vision = any(name in train_dataset.column_names for name in ("image", "images", "videos"))
    if "images" in train_dataset.column_names:
        image_processor = getattr(tokenizer, "image_processor", None)
        if image_processor is None:
            print("ERROR: multi-frame rows need an image processor.", file=sys.stderr)
            return 1
        # Call-time images_kwargs were ignored by this processor, so a 22-frame
        # clip stayed at 1080p (~45k tokens) and the forward OOMed.
        image_processor.size = {
            "shortest_edge": min(65536, FRAME_MAX_PIXELS),
            "longest_edge": FRAME_MAX_PIXELS,
        }
        print(f"Frame pixel cap: {dict(image_processor.size)}")
    if "videos" in train_dataset.column_names:
        print(f"Video decode: {ensure_video_decode_backend()}")

    output_path.mkdir(parents=True, exist_ok=True)
    # warmup_steps below 1 is a ratio of the run in this transformers build.
    sft_kwargs = dict(
        max_length=MAX_SEQ_LENGTH,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        warmup_steps=WARMUP_RATIO,
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        logging_steps=1,
        output_dir=str(output_path / "trainer_state"),
        optim="adamw_8bit",
        bf16=True,
        fp16=False,
        seed=SEED,
        data_seed=SEED,
        dataset_num_proc=1,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        dataset_text_field="text",
        packing=False,
        shuffle_dataset=True,
        report_to="tensorboard",
        logging_dir=str(output_path / "logs"),
        save_strategy="epoch",
        save_total_limit=2,
        eval_strategy="no",
    )
    if "videos" in train_dataset.column_names:
        # TRL skips pre-tokenization only when the dataset has image/images keys.
        # Video rows must reach the collator as messages + videos paths.
        sft_kwargs["dataset_kwargs"] = {"skip_prepare_dataset": True}
        # Signature columns list images but not videos, so keep raw columns for the collator.
        sft_kwargs["remove_unused_columns"] = False

    # Vision rows are tokenized in the collator, so the loss mask lives there:
    # the stock collator trains on image placeholders and the prompt too.
    data_collator = (
        make_assistant_only_collator(tokenizer, MAX_SEQ_LENGTH, frame_max_pixels=FRAME_MAX_PIXELS) if vision else None
    )
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        args=SFTConfig(**sft_kwargs),
    )
    if not vision:
        trainer = train_on_responses_only(trainer, instruction_part=USER_PART, response_part=ASSISTANT_PART)

    run = {
        "model": str(model_path),
        "data": str(data_path),
        "max_seq_length": MAX_SEQ_LENGTH,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", GPU_ID),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "learning_rate": LEARNING_RATE,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "warmup_ratio": WARMUP_RATIO,
        "seed": SEED,
    }
    write_json(output_path / "train_args.json", run)
    print(
        f"Training: epochs={EPOCHS} seq={MAX_SEQ_LENGTH} "
        f"batch={BATCH_SIZE} accum={GRAD_ACCUM} lr={LEARNING_RATE} "
        f"lora_r={LORA_R} threads={CPU_THREADS} vision={vision} "
        f"train={train_count}"
    )
    print(f"Checkpoints: {output_path / 'trainer_state'}")
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("Interrupted — saving the adapter from the current weights.", file=sys.stderr)

    print(f"Saving LoRA adapter to {output_path}")
    model.save_pretrained(str(output_path))
    tokenizer.save_pretrained(str(output_path))
    print("Done.")
    return 0


def ensure_host_limits() -> None:
    """Re-exec once so glibc and OpenMP see the thread caps from process start."""
    if os.environ.get("VISION_GUARD_HOST_LIMITS") == "1":
        return
    threads = str(CPU_THREADS)
    os.environ.update(
        {
            "VISION_GUARD_HOST_LIMITS": "1",
            "MALLOC_ARENA_MAX": "2",
            "OMP_NUM_THREADS": threads,
            "OMP_DYNAMIC": "FALSE",
            "OMP_WAIT_POLICY": "PASSIVE",
            "MKL_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
            "VECLIB_MAXIMUM_THREADS": threads,
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", GPU_ID)
    # orig_argv keeps "-m vision_guard", which sys.argv loses.
    os.execv(sys.executable, sys.orig_argv)


def cli(argv: list[str] | None = None) -> int:
    ensure_host_limits()
    return main(argv)
