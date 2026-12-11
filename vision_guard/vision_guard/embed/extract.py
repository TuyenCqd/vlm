"""Last-token vectors from local Qwen3-VL (+ merged LoRA), and the embed-then-cluster command.

Each clip goes through the same chat as training (system prompt, user turn
holding only the video, generation prompt on). The vector is the hidden state
of the last prompt token, right before the reply, at one LLM layer.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..paths import BASE_MODEL, CLIPS_DIR, DATA_DIR, PHANTOM_ADAPTER, PHANTOM_PROMPT
from ..vectors import load_vectors, save_vectors
from .cluster import cluster, copy_clusters, read_names, resolve_names, sample_rows

DEFAULT_LIST = DATA_DIR / "v4-k10-videos.txt"


def embed_config(model: str, adapter: str, layer: int, prompt: str) -> str:
    """Stored next to the vectors; vectors with another config are not reused."""
    return json.dumps({"model": model, "adapter": adapter, "layer": layer, "prompt": prompt}, sort_keys=True)


def load_model(model_path: str, adapter: str, device: str):
    """Base model with the LoRA merged in, or the base alone when adapter is 'none'."""
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from ..chat import ensure_video_decode_backend

    print(f"Video decode: {ensure_video_decode_backend()}", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, dtype=torch.bfloat16, device_map=device)
    processor_path = model_path
    if adapter != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        processor_path = adapter
    model.eval()
    return model, AutoProcessor.from_pretrained(processor_path)


def embed_video(model, processor, path: Path, system: str, layer: int) -> np.ndarray:
    import torch

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": [{"type": "video", "video": str(path)}]},
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        out = model(**inputs, output_hidden_states=True, logits_to_keep=1)
    return out.hidden_states[layer][0, -1].float().cpu().numpy()


def embed_missing(
    todo: list[tuple[str, Path]],
    vectors: dict[str, np.ndarray],
    order: list[str],
    out: Path,
    config: str,
    model_path: str,
    adapter: str,
    device: str,
    system: str,
    layer: int,
) -> None:
    """Embed ``todo`` and rewrite ``out`` after every clip so a rerun skips finished files."""
    if not todo:
        return
    model, processor = load_model(model_path, adapter, device)
    for index, (name, path) in enumerate(todo, 1):
        started = time.time()
        vector = embed_video(model, processor, path, system, layer)
        if not np.all(np.isfinite(vector)):
            raise RuntimeError(f"{name}: non-finite embedding")
        vectors[name] = vector.astype(np.float32)
        save_vectors(out, order, vectors, config)
        print(f"{index:4d}/{len(todo)} {name} dim={vector.shape[0]} {time.time() - started:.1f}s", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vision_guard embed", description="Embed clips with local Qwen3-VL-2B (+LoRA) and cluster them"
    )
    parser.add_argument("--list", type=Path, default=DEFAULT_LIST)
    parser.add_argument("--clips", type=Path, default=CLIPS_DIR)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--adapter", default=str(PHANTOM_ADAPTER), help="LoRA adapter dir, or 'none' for the base model")
    parser.add_argument("--prompt", type=Path, default=PHANTOM_PROMPT)
    parser.add_argument("--layer", type=int, default=-1, help="Index into hidden_states (0 = embeddings, -1 = last)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sample", type=int, default=0, help="Random video count. 0 uses the full list")
    parser.add_argument("--k", type=int, default=100, help="Cluster count. 0 picks the best silhouette from 2..8")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    system = args.prompt.read_text(encoding="utf-8").strip()
    config = embed_config(args.model, str(args.adapter), args.layer, system)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    embed_path = args.out_dir / "v4-false-embeddings.npz"
    vectors = load_vectors(embed_path, config)
    rows = sample_rows(resolve_names(read_names(args.list), args.clips), args.sample, args.seed, set(vectors))
    order = [name for name, _ in rows]
    todo = [(name, path) for name, path in rows if name not in vectors]
    print(f"{len(rows)} videos ({len(rows) - len(todo)} already embedded, {len(todo)} new)", flush=True)
    embed_missing(todo, vectors, order, embed_path, config, args.model, args.adapter, args.device, system, args.layer)

    # A few hidden dims are ~80x the rest, so raw cosine is >0.97 for every
    # pair. Centering before the L2 norm in cluster() spreads them out.
    mean = np.mean([vectors[name] for name in order], axis=0)
    summary = cluster({name: vectors[name] - mean for name in order}, order, args.k, args.seed)
    summary.update(
        videos=len(order),
        dim=int(vectors[order[0]].shape[0]),
        embeddings=str(embed_path),
        model=args.model,
        adapter=str(args.adapter),
        layer=args.layer,
        prompt=str(args.prompt),
        sample=len(order),
        seed=args.seed,
    )
    summary["cluster_dir"] = str(copy_clusters(rows, summary, args.out_dir / "v4-false-clusters"))
    report_path = args.out_dir / "v4-false-clusters.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("videos", "dim", "k", "silhouette")}, indent=2))
    print(f"Wrote {embed_path}")
    print(f"Wrote {report_path}")
    return 0
