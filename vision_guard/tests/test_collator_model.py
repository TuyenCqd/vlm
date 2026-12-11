"""Assistant-only loss mask with the real Qwen3-VL processor. Skipped when the base model is not on disk."""

from __future__ import annotations

import pytest
from PIL import Image

from conftest import BASE_MODEL

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(not (BASE_MODEL / "preprocessor_config.json").is_file(), reason=f"{BASE_MODEL} not found"),
]


@pytest.fixture(scope="module")
def processor():
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(str(BASE_MODEL))


def test_collator_masks_everything_before_the_last_assistant_reply(impl, processor, tmp_path):
    frame = tmp_path / "f.png"
    Image.new("RGB", (64, 64), "gray").save(frame)
    example = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "<image>what?"},
            {"role": "assistant", "content": '{"violation": false}'},
        ],
        "images": [str(frame)],
    }
    collator = impl.make_assistant_only_collator(processor, 4096, frame_max_pixels=64 * 64)
    batch = collator.torch_call([example])
    labels = batch["labels"][0].tolist()
    ids = batch["input_ids"][0].tolist()
    kept = [token for token, label in zip(ids, labels) if label != -100]
    assert processor.tokenizer.decode(kept) == '{"violation": false}<|im_end|>\n'


def test_collator_never_truncates_image_rows(impl, processor, tmp_path):
    frame = tmp_path / "f.png"
    Image.new("RGB", (64, 64), "gray").save(frame)
    example = {
        "messages": [{"role": "user", "content": "<image>q"}, {"role": "assistant", "content": "a"}],
        "images": [str(frame)],
    }
    collator = impl.make_assistant_only_collator(processor, 8, frame_max_pixels=64 * 64)
    batch = collator.torch_call([example])
    assert batch["input_ids"].shape[1] > 8
    kept = [t for t, label in zip(batch["input_ids"][0].tolist(), batch["labels"][0].tolist()) if label != -100]
    assert processor.tokenizer.decode(kept) == "a<|im_end|>\n"
