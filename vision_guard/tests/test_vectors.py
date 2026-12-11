"""Last-token vectors, npz caches and k-means (embed_lora_clusters.py, cluster_v4_false.py, infer_filter_head.py)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from conftest import touch


def test_embed_config_is_stable_json(impl):
    config = impl.embed_config("/models/base", "/lora", -1, "PROMPT")
    assert config == json.dumps({"model": "/models/base", "adapter": "/lora", "layer": -1, "prompt": "PROMPT"}, sort_keys=True)


def test_save_and_load_vectors(impl, tmp_path, capsys):
    path = tmp_path / "embeddings.npz"
    vectors = {"a": np.arange(3, dtype=np.float32), "b": np.ones(3, dtype=np.float32)}
    impl.save_vectors(path, ["b", "missing", "a"], vectors, "CFG")
    assert not (tmp_path / "embeddings.partial.npz").exists()
    saved = np.load(path)
    assert saved["names"].tolist() == ["b", "a"] and str(saved["instruction"]) == "CFG"

    loaded = impl.load_saved_vectors(path, "CFG")
    assert list(loaded) == ["b", "a"] and loaded["a"].dtype == np.float32
    np.testing.assert_array_equal(loaded["a"], vectors["a"])
    assert impl.load_saved_vectors(path, "OTHER") == {}
    assert "different model, adapter, layer or prompt" in capsys.readouterr().out
    assert impl.load_saved_vectors(tmp_path / "none.npz", "CFG") == {}

    assert set(impl.load_vectors_strict(path, "CFG")) == {"a", "b"}
    assert impl.load_vectors_strict(tmp_path / "none.npz", "CFG") == {}
    with pytest.raises(ValueError, match="used a different model, adapter, layer or prompt"):
        impl.load_vectors_strict(path, "OTHER")

    vectors_read, config = impl.read_npz(path)
    assert config == "CFG" and list(vectors_read) == ["b", "a"]


class _Inputs(dict):
    def to(self, device):
        self["device"] = device
        return self


class _Processor:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return _Inputs(input_ids=torch.zeros(1, 4))


class _Model:
    device = "cpu"

    def __init__(self):
        self.kwargs = None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        states = tuple(torch.arange(12, dtype=torch.bfloat16).reshape(1, 4, 3) + layer for layer in range(3))

        class Out:
            hidden_states = states

        return Out()


def test_embed_video_takes_last_prompt_token(impl, tmp_path):
    processor, model = _Processor(), _Model()
    vector = impl.embed_video(model, processor, tmp_path / "a.mp4", "SYS", -1)
    np.testing.assert_array_equal(vector, np.array([11.0, 12.0, 13.0], dtype=np.float32))
    assert vector.dtype == np.float32
    messages, kwargs = processor.calls[0]
    assert messages == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": [{"type": "video", "video": str(tmp_path / "a.mp4")}]},
    ]
    assert kwargs == {"tokenize": True, "add_generation_prompt": True, "return_dict": True, "return_tensors": "pt"}
    assert model.kwargs["output_hidden_states"] is True and model.kwargs["logits_to_keep"] == 1
    assert model.kwargs["device"] == "cpu"
    np.testing.assert_array_equal(impl.embed_video(model, processor, tmp_path / "a.mp4", "S", 0), [9.0, 10.0, 11.0])


# --- clustering ---
def test_read_names_resolve_and_sample(impl, tmp_path):
    names_file = tmp_path / "videos.txt"
    names_file.write_text("# comment\na.mp4\n\nb.mp4\nc.mp4\n", encoding="utf-8")
    assert impl.read_names(names_file) == ["a.mp4", "b.mp4", "c.mp4"]
    names_file.write_text("a.mp4\na.mp4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate name"):
        impl.read_names(names_file)
    names_file.write_text("# only\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no video names"):
        impl.read_names(names_file)

    clips = tmp_path / "clips"
    for name in ("a.mp4", "b.mp4", "c.mp4"):
        touch(clips / "cam" / name)
    rows = impl.resolve_names(["a.mp4", "b.mp4", "c.mp4"], clips)
    assert rows == [(n, clips / "cam" / n) for n in ("a.mp4", "b.mp4", "c.mp4")]
    with pytest.raises(ValueError, match=r"could not resolve videos:\nz.mp4 \(0 hits\)"):
        impl.resolve_names(["z.mp4"], clips)
    with pytest.raises(ValueError, match="clips directory not found"):
        impl.resolve_names(["a.mp4"], tmp_path / "none")

    assert impl.sample_rows(rows, 0, 1) == rows
    kept = impl.sample_rows(rows, 2, 0, {"c.mp4"})
    assert len(kept) == 2 and ("c.mp4", clips / "cam" / "c.mp4") in kept
    assert impl.sample_rows(rows, 1, 0, {"b.mp4"}) == [rows[1]]
    with pytest.raises(ValueError, match="already embedded"):
        impl.sample_rows(rows, 1, 0, {"a.mp4", "b.mp4"})
    picked = impl.sample_rows(rows, 2, 7)
    assert picked == impl.sample_rows(rows, 2, 7)


def _blobs():
    rng = np.random.default_rng(0)
    order, vectors = [], {}
    for blob, center in enumerate(([5, 0, 0], [0, 5, 0], [0, 0, 5])):
        for i in range(6):
            name = f"c{blob}_{i}"
            order.append(name)
            vectors[name] = np.array(center, dtype=np.float64) + rng.normal(0, 0.1, 3)
    return order, vectors


def test_cluster_fixed_k_and_sweep(impl):
    order, vectors = _blobs()
    summary = impl.cluster(vectors, order, 3, 0)
    groups = sorted(sorted(item["files"]) for item in summary["clusters"])
    assert groups == [[f"c{b}_{i}" for i in range(6)] for b in range(3)]
    assert summary["k"] == 3 and summary["silhouette"] > 0.9
    assert [row["k"] for row in summary["sweep"]] == [3]
    assert sorted(summary) == ["clusters", "inertia", "k", "silhouette", "sweep"]
    swept = impl.cluster(vectors, order, 0, 0)
    assert [row["k"] for row in swept["sweep"]] == list(range(2, 9))
    assert swept["k"] == 3


def test_kmeans_and_silhouette_are_deterministic(impl):
    order, vectors = _blobs()
    x = np.stack([vectors[name] for name in order])
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    labels, inertia = impl.kmeans(x, 3, 0, restarts=2, steps=10)
    again, inertia2 = impl.kmeans(x, 3, 0, restarts=2, steps=10)
    np.testing.assert_array_equal(labels, again)
    assert inertia == inertia2
    assert impl.silhouette(x, np.zeros(len(x), dtype=int)) == -1.0


def test_copy_clusters(impl, tmp_path):
    a = touch(tmp_path / "src" / "a.mp4", b"a")
    b = touch(tmp_path / "src" / "b.mp4", b"b")
    dest = tmp_path / "clusters"
    touch(dest / "stale.txt")
    summary = {"clusters": [{"id": 0, "files": ["a.mp4"]}, {"id": 1, "files": ["b.mp4"]}]}
    assert impl.copy_clusters([("a.mp4", a), ("b.mp4", b)], summary, dest) == dest
    assert sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()) == [
        "cluster-0/a.mp4",
        "cluster-1/b.mp4",
    ]


def test_embed_and_cluster_reuses_saved_vectors(impl, tmp_path):
    order, vectors = _blobs()
    clips = tmp_path / "clips"
    for name in order:
        touch(clips / "cam" / f"{name}.mp4", name.encode())
    names_file = tmp_path / "videos.txt"
    names_file.write_text("".join(f"{name}.mp4\n" for name in order), encoding="utf-8")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text(" SYS \n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    config = impl.embed_config("base", "lora", -1, "SYS")
    impl.save_vectors(out / "v4-false-embeddings.npz", [f"{n}.mp4" for n in order], {f"{n}.mp4": v for n, v in vectors.items()}, config)
    args = ["--list", str(names_file), "--clips", str(clips), "--model", "base", "--adapter", "lora", "--prompt", str(prompt),
            "--k", "3", "--out-dir", str(out)]
    assert impl.embed_and_cluster(args) == 0
    report = json.loads((out / "v4-false-clusters.json").read_text())
    assert report["videos"] == 18 and report["dim"] == 3 and report["k"] == 3
    assert report["model"] == "base" and report["adapter"] == "lora" and report["layer"] == -1 and report["seed"] == 0
    assert report["cluster_dir"] == str(out / "v4-false-clusters")
    assert sorted(len(item["files"]) for item in report["clusters"]) == [6, 6, 6]
    assert len(list((out / "v4-false-clusters").rglob("*.mp4"))) == 18
