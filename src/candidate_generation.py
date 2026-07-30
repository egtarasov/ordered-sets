from dataclasses import dataclass

import numpy as np

from .pattern_structure import CoverageIndex, covered_rows, interval_meet
from .ranking_metrics import score_candidates
from .topk_selection import rank_candidates, select_top_k, vote


@dataclass(frozen=True)
class CandidatePool:
    source_ids: np.ndarray
    labels: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    mean_width: np.ndarray
    tp: np.ndarray
    fp: np.ndarray
    fn: np.ndarray
    tn: np.ndarray
    scores: dict[str, np.ndarray]
    weights: np.ndarray
    generated: int

    def order(self, metric, random_seed=None):
        if metric == "random":
            return np.random.default_rng(random_seed).permutation(len(self.source_ids))
        return rank_candidates(self.scores[metric], self.scores["locality"], self.source_ids)

    def choose(self, metric, strategy, k, fallback, random_seed=None):
        k = len(self.source_ids) if k is None else k
        order = self.order(metric, random_seed)
        selected = (
            select_top_k(order, self.labels, k, strategy) if k else order
        )
        return selected, vote(self.labels[selected], self.weights[selected], fallback)


class LazyIntervalClassifier:
    def __init__(self, X, y, source_ids=None):
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y)
        if (
            self.X.ndim != 2 or self.X.shape[1] == 0
            or not np.isfinite(self.X).all()
            or self.y.shape != (len(self.X),)
            or set(self.y) != {0, 1}
        ):
            raise ValueError("Expected finite training features with binary labels 0 and 1")
        self.y = self.y.astype(int)
        self.source_ids = np.arange(len(X)) if source_ids is None else np.asarray(source_ids)
        if (
            self.source_ids.shape != self.y.shape
            or not np.issubdtype(self.source_ids.dtype, np.integer)
            or len(np.unique(self.source_ids)) != len(X)
        ):
            raise ValueError("Training source IDs must be unique integers, one per row")
        self.class_sizes = np.bincount(self.y, minlength=2)
        self.fallback = int(np.argmax(self.class_sizes))
        first, third = np.percentile(self.X, [25, 75], axis=0)
        iqr = third - first
        feature_range = np.ptp(self.X, axis=0)
        self.scale = np.where(iqr > 0, iqr, np.where(feature_range > 0, feature_range, 1))
        self.index = CoverageIndex(self.X, self.y)

    def candidates(self, query, *, max_width=None):
        query = np.asarray(query, dtype=float)
        if query.shape != self.X.shape[1:] or not np.isfinite(query).all():
            raise ValueError("Expected a finite query with the same features as training data")
        if max_width is not None and (not np.isfinite(max_width) or max_width < 0):
            raise ValueError("The width cap must be finite and nonnegative")
        lower, upper = interval_meet((query, query), (self.X, self.X))
        width = np.mean((upper - lower) / self.scale, axis=1)
        keep = np.ones(len(self.X), dtype=bool) if max_width is None else width <= max_width
        return self._score_pool(lower[keep], upper[keep], width[keep], keep)

    def _score_pool(self, lower, upper, width, keep):
        positive, total = self.index.counts(lower, upper)
        labels = self.y[keep]
        tp = np.where(labels == 1, positive, total - positive)
        fp = total - tp
        positives = self.class_sizes[labels]
        scores, weights = score_candidates(tp, fp, positives, len(self.X), width)
        return CandidatePool(
            self.source_ids[keep], labels, lower, upper, width,
            tp, fp, positives - tp, len(self.X) - positives - fp,
            scores, weights, len(self.X),
        )

    def examples(self, pool, candidate, query):
        """Return nearest covered supporter and opposer indices, when present."""
        covered = np.flatnonzero(
            covered_rows(self.X, pool.lower[candidate], pool.upper[candidate])
        )
        distance = np.linalg.norm((self.X[covered] - query) / self.scale, axis=1)
        ordered = covered[np.lexsort((self.source_ids[covered], distance))]
        supporter = ordered[self.y[ordered] == pool.labels[candidate]]
        opposer = ordered[self.y[ordered] != pool.labels[candidate]]
        return (supporter[0] if len(supporter) else None,
                opposer[0] if len(opposer) else None)
