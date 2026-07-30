from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer


ROOT = Path(__file__).resolve().parents[1]
BANKNOTE_FEATURES = ("variance", "skewness", "curtosis", "entropy")


@dataclass(frozen=True)
class Dataset:
    name: str
    title: str
    X: np.ndarray
    y: np.ndarray
    features: tuple[str, ...]
    labels: tuple[str, str]

    def unique_rows(self):
        """Keep the first exact feature vector and reject inconsistent labels."""
        _, first, inverse = np.unique(
            self.X, axis=0, return_index=True, return_inverse=True
        )
        if np.any(self.y != self.y[first][inverse]):
            raise ValueError(f"{self.name} has identical features with conflicting labels")
        return np.sort(first)


def load_datasets():
    banknote = np.loadtxt(
        ROOT / "data/raw/data_banknote_authentication.txt", delimiter=","
    )
    cancer = load_breast_cancer()
    return (
        Dataset(
            "banknote", "Banknote Authentication", banknote[:, :-1],
            banknote[:, -1].astype(int), BANKNOTE_FEATURES, ("class 0", "class 1"),
        ),
        Dataset(
            "breast_cancer", "Wisconsin Diagnostic Breast Cancer", cancer.data,
            1 - cancer.target, tuple(cancer.feature_names), ("benign", "malignant"),
        ),
    )


def describe(dataset):
    """Summarize all raw rows, including exact duplicates."""
    X, y = dataset.X, dataset.y
    return {
        "title": dataset.title,
        "rows": len(y),
        "features": list(dataset.features),
        "feature_type": "continuous numeric",
        "labels": list(dataset.labels),
        "missing": int(np.count_nonzero(~np.isfinite(X))),
        "class_counts": [int(np.count_nonzero(y == label)) for label in (0, 1)],
        "feature_quantiles": np.percentile(X, [0, 25, 50, 75, 100], axis=0).T.tolist(),
        "exact_duplicates": len(y) - len(dataset.unique_rows()),
    }
