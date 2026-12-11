"""Linear head and top-k vote on cached vectors (train_vector_head.py, vote_neg1876.py, neighbors_v11.py)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import write_jsonl


def test_split_seed0_holds_out_8_and_200(impl):
    positives = [f"p{i}" for i in range(20)]
    negatives = [f"n{i}" for i in range(300)]
    train_pos, train_neg, test_pos, test_neg = impl.split(positives, negatives)
    rng = np.random.default_rng(0)
    pos, neg = np.array(positives), np.array(negatives)
    rng.shuffle(pos)
    rng.shuffle(neg)
    assert test_pos == pos[:8].tolist() and train_pos == pos[8:].tolist()
    assert test_neg == neg[:200].tolist() and train_neg == neg[200:].tolist()


def test_fit_predict_counts(impl):
    rng = np.random.default_rng(3)
    x = np.vstack([rng.normal(1.5, 1, (10, 4)), rng.normal(-1.5, 1, (40, 4))])
    x[:, 3] = 7.0
    y = np.array([1] * 10 + [0] * 40)
    mean, std, weight, bias = impl.fit_head(x, y)
    assert std[3] == 1.0 and mean[3] == 7.0
    prob = impl.predict_head(x, mean, std, weight, bias)
    assert prob.shape == (50,) and np.all((prob > 0) & (prob < 1))
    counts = impl.head_counts(y, prob)
    assert counts == {"positive": "10/10", "negative": "40/40", "false_positive": 0, "false_negative": 0}
    assert impl.head_counts(np.array([1, 0, 0]), np.array([0.2, 0.5, 0.1])) == {
        "positive": "0/1",
        "negative": "1/2",
        "false_positive": 1,
        "false_negative": 1,
    }
    vectors = {"a": np.ones(2, dtype=np.float32), "b": np.zeros(2, dtype=np.float32)}
    stacked = impl.stack_matrix(["b", "a"], vectors)
    assert stacked.dtype == np.float64 and stacked.tolist() == [[0, 0], [1, 1]]


def test_head_probs_from_saved_npz(impl, tmp_path):
    head = tmp_path / "head.npz"
    np.savez(head, mean=np.zeros(2), std=np.ones(2), weight=np.array([1.0, -1.0]), bias=np.array(0.5))
    probs = impl.head_probs(np.array([[0.0, 0.0], [2.0, 0.0]]), head)
    np.testing.assert_allclose(probs, 1 / (1 + np.exp(-np.array([0.5, 2.5]))))
    with pytest.raises(ValueError, match="embedding dim 3 != head dim 2"):
        impl.head_probs(np.zeros((1, 3)), head)


def test_vote(impl):
    vote, margin, pos, neg = impl.vote(np.array([0.9, 0.5, -0.3]), np.array([True, False, True]))
    assert (vote, round(margin, 6), pos, neg) == (True, round(0.4 / 1.4, 6), 0.9, 0.5)
    assert impl.vote(np.array([-1.0, -1.0]), np.array([True, False])) == (True, 0.0, 0.0, 0.0)


def _reply(violation, punches=()):
    return json.dumps({"punches": list(punches), "violation": violation})


def _train_row(path, violation):
    return {"messages": [{"role": "user", "content": "<video>"}, {"role": "assistant", "content": _reply(violation)}], "videos": [path]}


def test_clip_labels(impl, tmp_path):
    train = write_jsonl(
        tmp_path / "train.jsonl",
        [
            _train_row("/c/a.mp4", True),
            _train_row("/c/windows/a__t1.0.mp4", True),
            _train_row("/c/b.mp4", False),
            _train_row("/c/b.mp4", True),
        ],
    )
    evalset = write_jsonl(
        tmp_path / "eval.jsonl",
        [{**_train_row("/c/c.mp4", False), "truth": True}, {**_train_row("/c/a.mp4", True), "truth": True}],
    )
    assert impl.clip_labels(train, evalset) == {
        "a.mp4": {"violation": True, "punches": "no punch", "in_train": True, "conflict": False},
        "b.mp4": {"violation": False, "punches": "no punch", "in_train": True, "conflict": True},
        "c.mp4": {"violation": True, "punches": "no punch", "in_train": False, "conflict": False},
    }


@pytest.fixture
def phantom_vectors(tmp_path):
    """168 gallery clips (36 positive), 1876 day-11 negatives, the shape train_vector_head.py expects."""
    rng = np.random.default_rng(5)
    positives = [f"pos{i}.mp4" for i in range(36)]
    gallery_neg = [f"gneg{i}.mp4" for i in range(132)]
    train_rows = [_train_row(f"/c/{n}", True) for n in positives] + [_train_row(f"/c/{n}", False) for n in gallery_neg]
    train = write_jsonl(tmp_path / "train-window-v9.jsonl", train_rows)
    evalset = write_jsonl(
        tmp_path / "eval-phantom-train.jsonl",
        [{**_train_row(f"/c/{n}", True), "file": n, "truth": True} for n in positives]
        + [{**_train_row("/c/extra.mp4", False), "file": "extra.mp4", "truth": False}],
    )
    ref = {n: rng.normal(1.0, 1.0, 5).astype(np.float32) for n in positives}
    ref.update({n: rng.normal(-1.0, 1.0, 5).astype(np.float32) for n in gallery_neg})
    neg = {f"day{i}.mp4": rng.normal(-1.0, 1.0, 5).astype(np.float32) for i in range(1876)}
    return train, evalset, ref, neg


def test_vote_counts(impl, phantom_vectors):
    train, evalset, ref, neg = phantom_vectors
    vectors = {**neg, **ref}
    names = ["pos0.mp4", "pos1.mp4", "day0.mp4", "day1.mp4", "day2.mp4"]
    y = np.array([1, 1, 0, 0, 0])
    counts = impl.vote_counts(names, y, vectors, ref, train, evalset)
    assert counts == {"positive": "2/2", "negative": "3/3", "false_positive": 0, "false_negative": 0}


def test_train_phantom_head_end_to_end(impl, phantom_vectors, tmp_path):
    train, evalset, ref, neg = phantom_vectors
    ref_npz, neg_npz = tmp_path / "ref.npz", tmp_path / "neg.npz"
    impl.save_vectors(ref_npz, list(ref), ref, "CFG")
    impl.save_vectors(neg_npz, list(neg), neg, "CFG")
    out = tmp_path / "vector-head-holdout"
    assert impl.train_phantom_head(ref_npz, neg_npz, evalset, train, out) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["seed"] == 0 and summary["threshold"] == 0.5
    assert summary["train_clips"] == {"positive": 28, "negative": 1676}
    assert summary["test_clips"] == {"positive": 8, "negative": 200}
    assert summary["test"]["positive"] == "8/8"
    assert set(summary["vote_top5_on_test"]) == {"positive", "negative", "false_positive", "false_negative"}
    assert len(summary["test_positives"]) == 8
    split = json.loads((out / "split.json").read_text())
    assert len(split["test_neg"]) == 200 and len(split["train_pos"]) == 28
    assert np.load(out / "head.npz")["weight"].shape == (5,)


def test_train_phantom_head_rejects_mixed_configs(impl, phantom_vectors, tmp_path):
    train, evalset, ref, neg = phantom_vectors
    impl.save_vectors(tmp_path / "ref.npz", list(ref), ref, "A")
    impl.save_vectors(tmp_path / "neg.npz", list(neg), neg, "B")
    with pytest.raises(ValueError, match="different model setups"):
        impl.train_phantom_head(tmp_path / "ref.npz", tmp_path / "neg.npz", evalset, train, tmp_path / "out")
