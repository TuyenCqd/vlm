"""SFT entrypoint (trainning/main.py): defaults and the checks that run before the model loads."""

from __future__ import annotations

from conftest import REPO, write_jsonl


def test_train_defaults(impl):
    args = impl.train_parse_args([])
    assert args.model == "/mnt/sdh1/tienpq/projects/qwen/models/Qwen3-VL-2B-Instruct"
    assert args.data == str(REPO / "trainning" / "data" / "train.jsonl")
    assert args.output == str(REPO / "trainning" / "outputs" / "lora-qwen3vl-2b-tailgate-v5")
    custom = impl.train_parse_args(["--model", "m", "--data", "d", "--output", "o"])
    assert (custom.model, custom.data, custom.output) == ("m", "d", "o")


def test_train_hyperparameters(impl):
    assert impl.TRAIN_DEFAULTS == {
        "MAX_SEQ_LENGTH": 49152,
        "FRAME_MAX_PIXELS": 520 * 32 * 32,
        "EPOCHS": 3,
        "BATCH_SIZE": 4,
        "GRAD_ACCUM": 2,
        "LEARNING_RATE": 2e-4,
        "LORA_R": 16,
        "LORA_ALPHA": 16,
        "WARMUP_RATIO": 0.05,
        "SEED": 3407,
        "GPU_ID": "1",
        "CPU_THREADS": 4,
    }


def test_train_main_fails_fast_on_bad_inputs(impl, tmp_path, capsys):
    data = write_jsonl(tmp_path / "train.jsonl", [{"messages": [{"role": "user", "content": "q"}]}])
    assert impl.train_main(["--model", str(tmp_path / "none"), "--data", str(data), "--output", str(tmp_path / "o")]) == 1
    assert "ERROR: model path not found" in capsys.readouterr().err
    assert impl.train_main(["--model", str(tmp_path), "--data", str(tmp_path / "x.jsonl"), "--output", str(tmp_path / "o")]) == 1
    assert "ERROR: data file not found" in capsys.readouterr().err
    assert impl.train_main(["--model", str(tmp_path), "--data", str(data), "--output", str(tmp_path / "o")]) == 1
    assert "need at least one user and one assistant turn" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()
