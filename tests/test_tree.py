"""Correctness of the impurity measures, the split search and the trees."""

import unittest

import numpy as np
from sklearn.tree import DecisionTreeClassifier as SkTreeClassifier
from sklearn.tree import DecisionTreeRegressor as SkTreeRegressor

from decision_tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text
from decision_tree.data import load_classification
from decision_tree.tree import entropy, gini


def brute_force_stump(x, y, impurity):
    """Try every threshold of every feature the slow, obvious way."""
    def node_impurity(labels):
        return impurity(np.bincount(labels, minlength=y.max() + 1))

    best = (np.inf, None, None)
    for j in range(x.shape[1]):
        values = np.unique(x[:, j])
        for t in (values[:-1] + values[1:]) / 2:
            left, right = y[x[:, j] <= t], y[x[:, j] > t]
            score = (len(left) * node_impurity(left) + len(right) * node_impurity(right)) / len(y)
            if score < best[0] - 1e-12:
                best = (score, j, t)
    return best


class ImpurityTests(unittest.TestCase):
    def test_gini_known_values(self):
        self.assertAlmostEqual(gini([10, 0]), 0.0)
        self.assertAlmostEqual(gini([5, 5]), 0.5)
        self.assertAlmostEqual(gini([1, 1, 1, 1]), 0.75)

    def test_entropy_known_values(self):
        self.assertAlmostEqual(entropy([10, 0]), 0.0)
        self.assertAlmostEqual(entropy([5, 5]), 1.0)
        self.assertAlmostEqual(entropy([1, 1, 1, 1]), 2.0)

    def test_vectorized_over_rows(self):
        np.testing.assert_allclose(gini([[10, 0], [5, 5]]), [0.0, 0.5])


class SplitSearchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = rng.normal(size=(80, 4)).round(1)      # rounding creates ties
        self.y = ((self.x[:, 1] + 0.5 * self.x[:, 2]) > 0).astype(int)

    def test_stump_matches_brute_force(self):
        for name, impurity in (("gini", gini), ("entropy", entropy)):
            with self.subTest(criterion=name):
                tree = DecisionTreeClassifier(criterion=name, max_depth=1).fit(self.x, self.y)
                _, feature, threshold = brute_force_stump(self.x, self.y, impurity)
                self.assertEqual(tree.root_.feature, feature)
                self.assertAlmostEqual(tree.root_.threshold, threshold)

    def test_regression_stump_matches_sklearn(self):
        y = self.x[:, 0] ** 2 + 0.1 * self.x[:, 3]
        ours = DecisionTreeRegressor(max_depth=1).fit(self.x, y)
        theirs = SkTreeRegressor(max_depth=1).fit(self.x, y)
        self.assertEqual(ours.root_.feature, theirs.tree_.feature[0])
        self.assertAlmostEqual(ours.root_.threshold, theirs.tree_.threshold[0], places=6)


class ClassifierTests(unittest.TestCase):
    def test_unlimited_tree_fits_training_data(self):
        splits = load_classification()
        x, y = splits["train"]
        tree = DecisionTreeClassifier().fit(x, y)
        np.testing.assert_array_equal(tree.predict(x), y)

    def test_same_predictions_as_sklearn(self):
        """With all features at every split the greedy tree is deterministic,
        so it should agree with sklearn up to tie-breaking between equal splits."""
        splits = load_classification()
        (x, y), (x_val, _) = splits["train"], splits["val"]
        for depth in (1, 2, 3, 5):
            ours = DecisionTreeClassifier(max_depth=depth).fit(x, y)
            theirs = SkTreeClassifier(max_depth=depth, random_state=0).fit(x, y)
            agreement = np.mean(ours.predict(x_val) == theirs.predict(x_val))
            self.assertGreaterEqual(agreement, 0.95, f"depth={depth}")

    def test_max_depth_and_min_samples_leaf_are_respected(self):
        x, y = load_classification()["train"]
        tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10).fit(x, y)
        self.assertLessEqual(tree.get_depth(), 3)

        def smallest_leaf(node):
            if node.is_leaf:
                return node.n_samples
            return min(smallest_leaf(node.left), smallest_leaf(node.right))
        self.assertGreaterEqual(smallest_leaf(tree.root_), 10)

    def test_string_labels_and_probabilities(self):
        x = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = np.array(["cat", "cat", "dog", "dog"])
        tree = DecisionTreeClassifier().fit(x, y)
        np.testing.assert_array_equal(tree.predict([[0.5], [2.5]]), ["cat", "dog"])
        np.testing.assert_allclose(tree.predict_proba(x).sum(axis=1), 1.0)

    def test_feature_importances(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(200, 3))
        y = (x[:, 2] > 0).astype(int)                     # only feature 2 matters
        tree = DecisionTreeClassifier().fit(x, y)
        self.assertAlmostEqual(tree.feature_importances_.sum(), 1.0)
        self.assertEqual(np.argmax(tree.feature_importances_), 2)

    def test_constant_target_gives_single_leaf(self):
        tree = DecisionTreeClassifier().fit(np.arange(10.0).reshape(-1, 1), np.ones(10))
        self.assertEqual(tree.get_n_leaves(), 1)

    def test_export_text(self):
        x = np.array([[0.0], [1.0], [2.0], [3.0]])
        text = export_text(DecisionTreeClassifier().fit(x, [0, 0, 1, 1]), ["size"])
        self.assertIn("size <= 1.50", text)


class RegressorTests(unittest.TestCase):
    def test_piecewise_constant_function_is_learned_exactly(self):
        x = np.linspace(0, 1, 50).reshape(-1, 1)
        y = np.where(x[:, 0] < 0.3, 1.0, np.where(x[:, 0] < 0.7, 5.0, -2.0))
        tree = DecisionTreeRegressor().fit(x, y)
        np.testing.assert_allclose(tree.predict(x), y)
        self.assertEqual(tree.get_n_leaves(), 3)

    def test_deeper_tree_has_lower_training_error(self):
        rng = np.random.default_rng(2)
        x = rng.uniform(-3, 3, size=(300, 1))
        y = np.sin(x[:, 0]) + rng.normal(scale=0.1, size=300)
        errors = [np.mean((DecisionTreeRegressor(max_depth=d).fit(x, y).predict(x) - y) ** 2)
                  for d in (1, 2, 4, 8)]
        self.assertEqual(errors, sorted(errors, reverse=True))


if __name__ == "__main__":
    unittest.main()
