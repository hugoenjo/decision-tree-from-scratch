"""CART decision trees for classification and regression, written with NumPy.

The best split of a node is found for every candidate feature in one pass:
the samples are sorted by that feature, class counts (or sums of y and y²)
are accumulated with ``cumsum``, and the impurity of every possible split
position is computed at once. That is O(n log n) per feature instead of the
O(n²) of trying each threshold separately.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Node:
    """One node of a fitted tree. Leaves have ``feature is None``."""

    value: np.ndarray            # class probabilities (classifier) or [mean] (regressor)
    n_samples: int
    impurity: float
    feature: int | None = None
    threshold: float | None = None
    left: "Node | None" = None   # samples with x[feature] <= threshold
    right: "Node | None" = None

    @property
    def is_leaf(self):
        return self.feature is None


# ---------------------------------------------------------------------------
# Impurity measures. Each takes per-class counts with shape (..., n_classes)
# and returns the impurity of every row.
# ---------------------------------------------------------------------------

def gini(counts):
    """Gini impurity: 1 - sum_k p_k²."""
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, n, out=np.zeros_like(counts), where=n > 0)
    return 1.0 - np.sum(p**2, axis=-1)


def entropy(counts):
    """Shannon entropy in bits: -sum_k p_k log2 p_k, with 0 log 0 = 0."""
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, n, out=np.zeros_like(counts), where=n > 0)
    logp = np.log2(p, out=np.zeros_like(p), where=p > 0)
    return -np.sum(p * logp, axis=-1)


CRITERIA = {"gini": gini, "entropy": entropy}


class _BaseTree:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, min_impurity_decrease=0.0, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.min_impurity_decrease = min_impurity_decrease
        self.random_state = random_state

    # --- hooks implemented by the subclasses -------------------------------
    def _prepare_targets(self, y):
        raise NotImplementedError

    def _node_value_and_impurity(self, y):
        raise NotImplementedError

    def _split_impurities(self, y_sorted):
        """Weighted child impurity for every split position 1..n-1."""
        raise NotImplementedError

    # --- fitting -----------------------------------------------------------
    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2:
            raise ValueError("x must be a 2-D array of shape (n_samples, n_features)")
        if len(x) != len(y):
            raise ValueError("x and y have different numbers of samples")
        targets = self._prepare_targets(np.asarray(y))
        self.n_features_in_ = x.shape[1]
        self._n_try = self._resolve_max_features(x.shape[1])
        self._rng = np.random.default_rng(self.random_state)
        self._importances = np.zeros(x.shape[1])
        self.root_ = self._grow(x, targets, depth=0)
        total = self._importances.sum()
        self.feature_importances_ = (self._importances / total if total > 0
                                     else self._importances)
        return self

    def _resolve_max_features(self, n_features):
        mf = self.max_features
        if mf is None:
            return n_features
        if mf == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if mf == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(mf, float):
            return max(1, int(mf * n_features))
        return min(int(mf), n_features)

    def _grow(self, x, y, depth):
        value, impurity = self._node_value_and_impurity(y)
        node = Node(value=value, n_samples=len(y), impurity=impurity)

        if (impurity <= 1e-12
                or len(y) < self.min_samples_split
                or len(y) < 2 * self.min_samples_leaf
                or (self.max_depth is not None and depth >= self.max_depth)):
            return node

        split = self._best_split(x, y, impurity)
        if split is None:
            return node

        feature, threshold, gain = split
        # Weighted impurity decrease, as in Breiman's "mean decrease in impurity".
        self._importances[feature] += len(y) * gain
        mask = x[:, feature] <= threshold
        node.feature, node.threshold = feature, threshold
        node.left = self._grow(x[mask], y[mask], depth + 1)
        node.right = self._grow(x[~mask], y[~mask], depth + 1)
        return node

    def _best_split(self, x, y, parent_impurity):
        n, n_features = x.shape
        features = (np.arange(n_features) if self._n_try == n_features
                    else self._rng.choice(n_features, self._n_try, replace=False))
        leaf = self.min_samples_leaf
        best_gain, best = self.min_impurity_decrease, None

        for j in features:
            order = np.argsort(x[:, j], kind="stable")
            xs = x[order, j]
            child = self._split_impurities(y[order])       # position i -> left = first i+1
            n_left = np.arange(1, n)
            valid = ((xs[:-1] < xs[1:])                    # cannot split equal values
                     & (n_left >= leaf) & (n - n_left >= leaf))
            if not valid.any():
                continue
            gains = np.where(valid, parent_impurity - child, -np.inf)
            i = int(np.argmax(gains))
            if gains[i] > best_gain + 1e-12:
                best_gain = gains[i]
                best = (int(j), (xs[i] + xs[i + 1]) / 2.0, float(gains[i]))
        return best

    # --- prediction --------------------------------------------------------
    def _leaf_values(self, x):
        x = np.asarray(x, dtype=float)
        out = np.empty((len(x), len(self.root_.value)))
        self._fill(self.root_, x, np.arange(len(x)), out)
        return out

    def _fill(self, node, x, idx, out):
        """Send a whole batch of rows down the tree at once."""
        if node.is_leaf or len(idx) == 0:
            out[idx] = node.value
            return
        go_left = x[idx, node.feature] <= node.threshold
        self._fill(node.left, x, idx[go_left], out)
        self._fill(node.right, x, idx[~go_left], out)

    # --- inspection --------------------------------------------------------
    def get_depth(self):
        def depth(node):
            return 0 if node.is_leaf else 1 + max(depth(node.left), depth(node.right))
        return depth(self.root_)

    def get_n_leaves(self):
        def leaves(node):
            return 1 if node.is_leaf else leaves(node.left) + leaves(node.right)
        return leaves(self.root_)


class DecisionTreeClassifier(_BaseTree):
    """CART classifier with Gini or entropy impurity."""

    def __init__(self, criterion="gini", **kwargs):
        super().__init__(**kwargs)
        if criterion not in CRITERIA:
            raise ValueError(f"criterion must be one of {sorted(CRITERIA)}")
        self.criterion = criterion

    def _prepare_targets(self, y):
        self.classes_, encoded = np.unique(y, return_inverse=True)
        self._impurity = CRITERIA[self.criterion]
        return encoded

    def _node_value_and_impurity(self, y):
        counts = np.bincount(y, minlength=len(self.classes_)).astype(float)
        return counts / counts.sum(), float(self._impurity(counts))

    def _split_impurities(self, y_sorted):
        n, k = len(y_sorted), len(self.classes_)
        one_hot = np.zeros((n, k))
        one_hot[np.arange(n), y_sorted] = 1.0
        left = np.cumsum(one_hot, axis=0)[:-1]             # counts left of each cut
        right = left[-1] + one_hot[-1] - left
        n_left = np.arange(1, n)[:, None]
        return (n_left[:, 0] * self._impurity(left)
                + (n - n_left[:, 0]) * self._impurity(right)) / n

    def predict_proba(self, x):
        return self._leaf_values(x)

    def predict(self, x):
        return self.classes_[np.argmax(self.predict_proba(x), axis=1)]


class DecisionTreeRegressor(_BaseTree):
    """CART regressor that minimizes the mean squared error of each split."""

    def _prepare_targets(self, y):
        return y.astype(float)

    def _node_value_and_impurity(self, y):
        return np.array([y.mean()]), float(y.var())

    def _split_impurities(self, y_sorted):
        n = len(y_sorted)
        s = np.cumsum(y_sorted)[:-1]
        s2 = np.cumsum(y_sorted**2)[:-1]
        n_left = np.arange(1, n)
        n_right = n - n_left
        # Sum of squared errors = sum(y²) - (sum y)² / n, for each side.
        sse_left = s2 - s**2 / n_left
        sse_right = (s2[-1] + y_sorted[-1]**2 - s2) - (s[-1] + y_sorted[-1] - s)**2 / n_right
        return (sse_left + sse_right) / n

    def predict(self, x):
        return self._leaf_values(x)[:, 0]


def export_text(tree, feature_names=None, decimals=2):
    """Readable text version of a fitted tree, similar to sklearn's export_text."""
    names = feature_names or [f"x[{i}]" for i in range(tree.n_features_in_)]
    lines = []

    def leaf_label(node):
        if isinstance(tree, DecisionTreeClassifier):
            return f"class: {tree.classes_[np.argmax(node.value)]}"
        return f"value: {node.value[0]:.{decimals}f}"

    def walk(node, indent):
        pad = "|   " * indent
        if node.is_leaf:
            lines.append(f"{pad}|--- {leaf_label(node)}  (n={node.n_samples})")
            return
        name, t = names[node.feature], node.threshold
        lines.append(f"{pad}|--- {name} <= {t:.{decimals}f}")
        walk(node.left, indent + 1)
        lines.append(f"{pad}|--- {name} >  {t:.{decimals}f}")
        walk(node.right, indent + 1)

    walk(tree.root_, 0)
    return "\n".join(lines)
