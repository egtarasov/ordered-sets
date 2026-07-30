import numpy as np


def interval_meet(first, second):
    """Return the meet under reverse box inclusion (the enclosing hull).

    Each input is a (lower, upper) pair. Arrays broadcast over leading axes.
    """
    lower_a, upper_a = first
    lower_b, upper_b = second
    return np.minimum(lower_a, lower_b), np.maximum(upper_a, upper_b)


def covered_rows(X, lower, upper):
    """Closed-box membership. This also gives a simple reference implementation."""
    return np.all((lower <= X) & (X <= upper), axis=1)


def reference_counts(X, y, lowers, uppers):
    positive, total = [], []
    for lower, upper in zip(lowers, uppers, strict=True):
        covered = covered_rows(X, lower, upper)
        positive.append(np.count_nonzero(covered & (y == 1)))
        total.append(np.count_nonzero(covered))
    return np.array(positive), np.array(total)


class CoverageIndex:
    """Intersect feature-wise interval extents using packed prefix bitsets."""

    def __init__(self, X, y):
        self.sorted_values = []
        self.prefixes = []
        words = (len(X) + 63) // 64
        for column in X.T:
            order = np.argsort(column, kind="stable")
            self.sorted_values.append(column[order])
            prefix = np.zeros((len(X) + 1, words), dtype=np.uint64)
            prefix[np.arange(1, len(X) + 1), order // 64] = (
                np.uint64(1) << (order % 64).astype(np.uint64)
            )
            self.prefixes.append(np.bitwise_xor.accumulate(prefix, axis=0))
        positive = np.flatnonzero(y == 1)
        self.positive_mask = np.zeros(words, dtype=np.uint64)
        np.bitwise_or.at(
            self.positive_mask, positive // 64,
            np.uint64(1) << (positive % 64).astype(np.uint64),
        )

    def counts(self, lowers, uppers):
        """Compute (label-1 count, total count) for each input box."""
        # Process a feature at a time so no candidate × row × feature array is needed.
        extent = np.full(
            (len(lowers), len(self.positive_mask)), np.iinfo(np.uint64).max, dtype=np.uint64
        )
        for lower, upper, values, prefix in zip(
            lowers.T, uppers.T, self.sorted_values, self.prefixes, strict=True
        ):
            start = np.searchsorted(values, lower, side="left")
            stop = np.searchsorted(values, upper, side="right")
            extent &= prefix[start] ^ prefix[stop]
        positive = np.bitwise_count(extent & self.positive_mask).sum(axis=1, dtype=int)
        total = np.bitwise_count(extent).sum(axis=1, dtype=int)
        return positive, total
