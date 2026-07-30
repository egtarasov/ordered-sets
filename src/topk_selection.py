from dataclasses import dataclass

import numpy as np


STRATEGIES = ("shared", "per_class")
MIN_WEIGHT = 0.08
MIN_MARGIN = 0.15


def rank_candidates(scores, locality, source_ids):
    """Break score ties by locality, then a fixed permutation of integer IDs."""
    tie_break = source_ids.astype(np.uint64) * np.uint64(11400714819323198485)
    return np.lexsort((tie_break, -locality, -scores))


def select_top_k(order, labels, k, strategy):
    if k < 1:
        raise ValueError("k must be positive")
    if strategy == "shared":
        return order[:k]
    if strategy != "per_class":
        raise ValueError(f"Unknown selection strategy {strategy!r}")
    ranked_classes = labels[order]
    reserved = np.zeros(len(order), dtype=bool)
    for label in (0, 1):
        reserved[np.flatnonzero(ranked_classes == label)[:k // 2]] = True
    reserved[np.flatnonzero(~reserved)[:k - np.count_nonzero(reserved)]] = True
    return order[reserved]


@dataclass(frozen=True)
class Decision:
    label: int
    votes: tuple[float, float]
    best_weight: float
    margin: float
    abstain: bool


def vote(labels, weights, fallback):
    scores = np.bincount(labels, weights=weights, minlength=2).astype(float)
    total = scores.sum()
    margin = abs(scores[1] - scores[0]) / total if total > 0 else 0.0
    best_weight = float(weights.max(initial=0))
    tie = np.isclose(scores[0], scores[1], rtol=1e-12, atol=1e-15)
    prediction = fallback if tie else int(scores[1] > scores[0])
    return Decision(
        prediction, (float(scores[0]), float(scores[1])), best_weight, float(margin),
        bool(best_weight < MIN_WEIGHT or margin < MIN_MARGIN),
    )
