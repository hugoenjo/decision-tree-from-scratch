"""Behavior of the random forests and the metrics."""

import unittest

import numpy as np

from decision_tree import (DecisionTreeClassifier, RandomForestClassifier,
                           RandomForestRegressor)
from decision_tree.data import load_classification
from decision_tree.metrics import accuracy, confusion_matrix, mse, r2


class ForestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = load_classification()

    def test_forest_beats_single_unpruned_tree_on_average(self):
        """On one small split a lucky tree can win, so compare over five splits."""
        tree_acc, forest_acc = [], []
        for seed in range(5):
            splits = load_classification(seed=seed)
            (x, y), (x_val, y_val) = splits["train"], splits["val"]
            tree_acc.append(accuracy(y_val, DecisionTreeClassifier().fit(x, y).predict(x_val)))
            forest = RandomForestClassifier(n_estimators=30, random_state=seed).fit(x, y)
            forest_acc.append(accuracy(y_val, forest.predict(x_val)))
        self.assertGreater(np.mean(forest_acc), np.mean(tree_acc))

    def test_oob_score_is_close_to_validation_accuracy(self):
        (x, y), (x_val, y_val) = self.splits["train"], self.splits["val"]
        forest = RandomForestClassifier(n_estimators=50, oob_score=True, random_state=0).fit(x, y)
        self.assertLess(abs(forest.oob_score_ - accuracy(y_val, forest.predict(x_val))), 0.05)

    def test_same_seed_gives_same_forest(self):
        x, y = self.splits["train"]
        preds = [RandomForestClassifier(n_estimators=10, random_state=3).fit(x, y)
                 .predict_proba(x) for _ in range(2)]
        np.testing.assert_array_equal(preds[0], preds[1])

    def test_probabilities_and_importances(self):
        x, y = self.splits["train"]
        forest = RandomForestClassifier(n_estimators=10, random_state=0).fit(x, y)
        np.testing.assert_allclose(forest.predict_proba(x).sum(axis=1), 1.0)
        self.assertAlmostEqual(forest.feature_importances_.sum(), 1.0)

    def test_bootstrap_missing_a_class_is_handled(self):
        x = np.arange(20.0).reshape(-1, 1)
        y = np.array([0] * 19 + [1])                     # class 1 often left out
        forest = RandomForestClassifier(n_estimators=20, random_state=0).fit(x, y)
        self.assertEqual(forest.predict_proba(x).shape, (20, 2))

    def test_regressor_learns_smooth_function(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-3, 3, size=(400, 2))
        y = np.sin(x[:, 0]) + 0.5 * x[:, 1]
        forest = RandomForestRegressor(n_estimators=30, oob_score=True, random_state=0).fit(x, y)
        x_new = rng.uniform(-3, 3, size=(200, 2))
        self.assertGreater(r2(np.sin(x_new[:, 0]) + 0.5 * x_new[:, 1], forest.predict(x_new)), 0.9)
        self.assertGreater(forest.oob_score_, 0.9)


class MetricTests(unittest.TestCase):
    def test_metrics(self):
        self.assertAlmostEqual(accuracy([1, 0, 1, 1], [1, 0, 0, 1]), 0.75)
        np.testing.assert_array_equal(confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1]),
                                      [[1, 1], [0, 2]])
        self.assertAlmostEqual(mse([1, 2, 3], [1, 2, 5]), 4 / 3)
        self.assertAlmostEqual(r2([1, 2, 3], [1, 2, 3]), 1.0)


if __name__ == "__main__":
    unittest.main()
