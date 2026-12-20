import unittest

import numpy as np

from model import recall_at_k, sgd_epoch, top_movies
from train import evaluate, split_ratings


class PrototypeTests(unittest.TestCase):
    def test_split_is_reproducible_and_keeps_each_user_in_training(self):
        users = np.array([0] * 5 + [1] * 10 + [2])
        first = split_ratings(users, 3, np.random.default_rng(42))
        second = split_ratings(users, 3, np.random.default_rng(42))
        train, test, _, offsets = first
        np.testing.assert_array_equal(train, second[0])
        np.testing.assert_array_equal(test, second[1])
        np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(users.size))
        np.testing.assert_array_equal(np.bincount(users[train]), [4, 8, 1])
        np.testing.assert_array_equal(np.bincount(users[test]), [1, 2])
        np.testing.assert_array_equal(offsets, [0, 5, 15, 16])

    def test_sgd_step_matches_manual_calculation(self):
        p = np.array([[2.0, 1.0]])
        q = np.array([[2.0, 0.4]])
        self.assertAlmostEqual(float(p[0] @ q[0]), 4.4)
        sgd_epoch(
            np.array([0]), np.array([0]), np.array([5.0]), np.array([0]),
            p, q, 0.0, 0.02, 0.04,
        )
        np.testing.assert_allclose(p, [[2.0224, 1.004]])
        np.testing.assert_allclose(q, [[2.0224, 0.41168]])
        self.assertLess(abs(5 - p[0] @ q[0]), 0.6)

    def test_top_movies_and_recall(self):
        scores = np.array([4.0, -np.inf, 3.2, 4.0, 4.0, 5.0])
        np.testing.assert_array_equal(top_movies(scores, 3), [5, 0, 3])
        self.assertEqual(len(top_movies(scores)), 5)
        self.assertEqual(len(top_movies(np.array([-np.inf]))), 0)
        self.assertEqual(recall_at_k(top_movies(scores, 3), np.array([1, 5])), 0.5)

    def test_metrics_with_unrated_movie_and_user_without_relevant_test_ratings(self):
        p = np.array([[1.0], [1.0]])
        q = np.array([[1.0], [0.5], [0.0]])
        train = np.array([0, 1]), np.array([0, 1]), np.array([4.0, 4.0])
        test = np.array([0, 0, 1]), np.array([1, 2, 2]), np.array([4.5, 4.0, 3.0])
        metrics = evaluate(p, q, 3.0, train, test, np.array([0, 1]))
        self.assertAlmostEqual(metrics["rmse_model"], np.sqrt(2 / 3))
        self.assertAlmostEqual(metrics["rmse_mean"], np.sqrt(3.25 / 3))
        self.assertEqual(metrics["recall_model"], 0.5)
        self.assertEqual(metrics["recall_popular"], 0.5)
        self.assertEqual(metrics["recall_skipped_users"], 1)
        self.assertEqual(metrics["test_ratings_untrained_movies"], 2)
