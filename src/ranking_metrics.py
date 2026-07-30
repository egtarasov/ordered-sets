import numpy as np


METRICS = ("precision", "support", "lift", "locality", "hybrid", "custom")
METRIC_LABELS = {
    "precision": "Precision",
    "support": "Support",
    "lift": "Lift",
    "locality": "Locality",
    "hybrid": "Precision × locality",
    "custom": "Prior-adjusted local support",
    "random": "Random pruning",
}


def score_candidates(tp, fp, class_size, train_size, mean_width):
    total = tp + fp
    prior = class_size / train_size
    precision = tp / total
    support = tp / class_size
    locality = 1 / (1 + mean_width)
    # Shrink precision toward the class prior with four prior weighted observations.
    adjusted = (tp - total * prior) / ((total + 4) * (1 - prior))
    scores = {
        "precision": precision,
        "support": support,
        "lift": precision / prior,
        "locality": locality,
        "hybrid": precision * locality,
        "custom": adjusted * np.sqrt(support) * locality,
    }
    # Fixed across ranking metrics, with no vote from at or below prior candidates.
    weight = np.maximum(precision - prior, 0) / (1 - prior)
    weight *= (tp / (tp + 2)) * locality
    return scores, weight
