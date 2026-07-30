"""Regression tests for packed extents, matched budgets, and evidence decisions."""

import unittest

import numpy as np

from src.candidate_generation import LazyIntervalClassifier
from src.pattern_structure import interval_meet, reference_counts
from src.topk_selection import select_top_k, vote


class LazyIntervalTests(unittest.TestCase):
    def test_interval_meet_encloses_boxes_and_is_associative(self):
        a, b, c = ((1, 2), (4, 8)), ((2, -1), (5, 3)), ((-3, 6), (3, 10))
        for got, expected in zip(interval_meet(a, b), ((1, -1), (5, 8)), strict=True):
            np.testing.assert_array_equal(got, expected)
        for left, right in zip(
            interval_meet(interval_meet(a, b), c),
            interval_meet(a, interval_meet(b, c)), strict=True,
        ):
            np.testing.assert_array_equal(left, right)

    def test_index_matches_reference_with_ties_closed_bounds_and_partial_words(self):
        rng = np.random.default_rng(202)
        for size in (2, 63, 64, 65, 137):
            X = rng.integers(-3, 7, (size, 5))
            y = np.arange(size) % 2
            model = LazyIntervalClassifier(X, y)
            for query in (X[0], np.full(5, 9), rng.integers(-4, 8, 5)):
                for width in (None, 0, 0.5):
                    pool = model.candidates(query, max_width=width)
                    positive, total = reference_counts(X, y, pool.lower, pool.upper)
                    np.testing.assert_array_equal(pool.tp + pool.fp, total)
                    np.testing.assert_array_equal(pool.tp, np.where(pool.labels == 1, positive, total-positive))
                    np.testing.assert_array_equal(pool.tp + pool.fp + pool.fn + pool.tn, size)
                    self.assertTrue(np.all(pool.tp >= 1))
                    self.assertTrue(np.all(pool.lower <= query))
                    self.assertTrue(np.all(pool.upper >= query))
                    if width is not None:
                        self.assertTrue(np.all(pool.mean_width <= width))

    def test_per_class_budget_fills_shortfall_and_preserves_global_rank(self):
        order = np.array([3, 1, 4, 0, 2, 5])
        labels = np.array([0, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(select_top_k(order, labels, 1, "per_class"), [3])
        np.testing.assert_array_equal(select_top_k(order, labels, 3, "per_class"), [3, 1, 2])
        np.testing.assert_array_equal(select_top_k(order, labels, 5, "per_class"), [3, 1, 4, 0, 2])
        np.testing.assert_array_equal(select_top_k(order, labels, 3, "shared"), [3, 1, 4])

    def test_vote_can_abstain_for_weak_or_conflicting_evidence(self):
        self.assertTrue(vote([1], np.array([0.04]), fallback=0).abstain)
        self.assertTrue(vote([0, 1], np.array([0.50, 0.47]), fallback=0).abstain)
        strong = vote([0, 1], np.array([0.1, 0.5]), fallback=0)
        self.assertEqual(strong.label, 1)
        self.assertFalse(strong.abstain)
        empty = vote(np.array([], dtype=int), np.array([]), fallback=0)
        self.assertEqual(empty.label, 0)
        self.assertTrue(empty.abstain)


if __name__ == "__main__":
    unittest.main()
