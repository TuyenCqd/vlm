"""python -m vision_guard <command> [args]. Each command imports its module only when run."""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "build-data": ("vision_guard.data.build_train", "main", "Build train JSONL (frames, clips, tailgate, phantom)"),
    "build-eval": ("vision_guard.data.build_eval", "main", "Build a phantom-punching eval JSONL"),
    "punch-windows": ("vision_guard.data.punch_windows", "main", "Add one post-punch window clip per training clip"),
    "phantom-review": ("vision_guard.data.phantom_review", "main", "Label review clips with the llm_test server"),
    "train": ("vision_guard.train.sft", "cli", "LoRA SFT of Qwen3-VL with Unsloth"),
    "eval-phantom": ("vision_guard.eval.phantom", "main", "Score phantom punching on a vLLM server"),
    "eval-tailgate": ("vision_guard.eval.tailgate", "main", "Tailgate v8: text, embeddings, linear head"),
    "embed": ("vision_guard.embed.extract", "main", "Embed clips with Qwen3-VL (+LoRA) and k-means them"),
    "train-head": ("vision_guard.head.train_phantom", "main", "Fit the phantom linear head on cached vectors"),
    "combine": ("vision_guard.pipeline.combine", "main", "Join vLLM text with the saved head on a clip list"),
    "infer-head": ("vision_guard.pipeline.infer_head", "main", "Score a clip list with a saved head only"),
    "review": ("vision_guard.review.app", "main", "Gradio review UI (phantom or tailgate)"),
}


def usage() -> str:
    width = max(len(name) for name in COMMANDS)
    lines = ["usage: python -m vision_guard <command> [args]", "", "commands:"]
    lines += [f"  {name:<{width}}  {help_text}" for name, (_, _, help_text) in COMMANDS.items()]
    lines += ["", "Run `python -m vision_guard <command> --help` for the arguments of one command."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] in ("-h", "--help"):
        print(usage())
        return 0
    if args[0] not in COMMANDS:
        print(f"unknown command: {args[0]}\n\n{usage()}", file=sys.stderr)
        return 2
    module_name, func_name, _ = COMMANDS[args[0]]
    return getattr(importlib.import_module(module_name), func_name)(args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
