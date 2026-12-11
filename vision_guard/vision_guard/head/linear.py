"""L2 logistic head on frozen vectors: z = (x - mean) / std, p = sigmoid(z . w + b)."""

from __future__ import annotations

import numpy as np

SEED = 0
POS_TEST = 8
NEG_TEST = 200
THRESHOLD = 0.5


def stack_matrix(names: list[str], vectors: dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([vectors[name] for name in names]).astype(np.float64)


def split(
    positives: list[str], negatives: list[str], seed: int = SEED, pos_test: int = POS_TEST, neg_test: int = NEG_TEST
) -> tuple[list[str], list[str], list[str], list[str]]:
    """(train_pos, train_neg, test_pos, test_neg). The first shuffled names are the holdout."""
    rng = np.random.default_rng(seed)
    pos = np.array(positives)
    neg = np.array(negatives)
    rng.shuffle(pos)
    rng.shuffle(neg)
    return pos[pos_test:].tolist(), neg[neg_test:].tolist(), pos[:pos_test].tolist(), neg[:neg_test].tolist()


def fit(train_x: np.ndarray, train_y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(mean, std, weight, bias). Standardization and the penalty use the train split only."""
    import torch

    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1e-6] = 1.0
    xz = (train_x - mean) / std
    count = np.array([(train_y == 0).sum(), (train_y == 1).sum()])
    sample_weight = np.where(train_y == 1, len(train_y) / (2 * count[1]), len(train_y) / (2 * count[0]))
    x = torch.tensor(xz, dtype=torch.float64)
    y = torch.tensor(train_y, dtype=torch.float64)
    sw = torch.tensor(sample_weight, dtype=torch.float64)
    weight = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([weight, bias], lr=1.0, max_iter=40, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss_i = torch.nn.functional.binary_cross_entropy_with_logits(x @ weight + bias, y, reduction="none")
        # Same objective as sklearn logistic regression, C=1: penalty on the
        # weights only, class-balanced sample weights on the data term.
        loss = 0.5 * weight.square().sum() + (sw * loss_i).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return mean, std, weight.detach().numpy(), float(bias.detach())


def predict(x: np.ndarray, mean: np.ndarray, std: np.ndarray, weight: np.ndarray, bias: float) -> np.ndarray:
    logit = ((x - mean) / std) @ weight + bias
    return 1.0 / (1.0 + np.exp(-logit))


def counts(y: np.ndarray, prob: np.ndarray, threshold: float = THRESHOLD) -> dict:
    pred = prob >= threshold
    return confusion(y, pred)


def confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(((y == 1) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    fp = int(((y == 0) & pred).sum())
    return {"positive": f"{tp}/{tp + fn}", "negative": f"{tn}/{tn + fp}", "false_positive": fp, "false_negative": fn}
