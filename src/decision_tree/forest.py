"""Random forests (Breiman, 2001) built from the trees in ``tree.py``.

Each tree is trained on a bootstrap sample of the data and looks at only a
random subset of the features at every split. Averaging many decorrelated,
low-bias trees reduces variance. The samples a tree did *not* see (about 37 %
of them) give a free validation estimate: the out-of-bag (OOB) score.
"""

import numpy as np

from .tree import DecisionTreeClassifier, DecisionTreeRegressor


class _BaseForest:
    _tree_class = None

    def __init__(self, n_estimators=100, max_features="sqrt", max_depth=None,
                 min_samples_leaf=1, bootstrap=True, oob_score=False,
                 random_state=None, **tree_kwargs):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.random_state = random_state
        self.tree_kwargs = tree_kwargs

    def fit(self, x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y)
        n = len(x)
        rng = np.random.default_rng(self.random_state)
        self._prepare(y)
        self.estimators_, self._oob_masks = [], []

        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, n) if self.bootstrap else np.arange(n)
            tree = self._tree_class(max_features=self.max_features,
                                    max_depth=self.max_depth,
                                    min_samples_leaf=self.min_samples_leaf,
                                    random_state=int(rng.integers(2**31)),
                                    **self.tree_kwargs)
            tree.fit(x[idx], y[idx])
            oob = np.ones(n, dtype=bool)
            oob[idx] = False
            self.estimators_.append(tree)
            self._oob_masks.append(oob)

        self.n_features_in_ = x.shape[1]
        self.feature_importances_ = np.mean(
            [t.feature_importances_ for t in self.estimators_], axis=0)
        if self.oob_score:
            if not self.bootstrap:
                raise ValueError("oob_score requires bootstrap=True")
            self._compute_oob(x, y)
        return self

    def _prepare(self, y):
        pass


class RandomForestClassifier(_BaseForest):
    _tree_class = DecisionTreeClassifier

    def _prepare(self, y):
        self.classes_ = np.unique(y)

    def _tree_proba(self, tree, x):
        """Probabilities in the forest's class order (a bootstrap may miss a class)."""
        proba = np.zeros((len(x), len(self.classes_)))
        cols = np.searchsorted(self.classes_, tree.classes_)
        proba[:, cols] = tree.predict_proba(x)
        return proba

    def predict_proba(self, x):
        x = np.asarray(x, dtype=float)
        return np.mean([self._tree_proba(t, x) for t in self.estimators_], axis=0)

    def predict(self, x):
        return self.classes_[np.argmax(self.predict_proba(x), axis=1)]

    def _compute_oob(self, x, y):
        votes = np.zeros((len(x), len(self.classes_)))
        for tree, oob in zip(self.estimators_, self._oob_masks):
            if oob.any():
                votes[oob] += self._tree_proba(tree, x[oob])
        seen = votes.sum(axis=1) > 0
        pred = self.classes_[np.argmax(votes[seen], axis=1)]
        self.oob_score_ = float(np.mean(pred == y[seen]))


class RandomForestRegressor(_BaseForest):
    _tree_class = DecisionTreeRegressor

    def __init__(self, n_estimators=100, max_features=1.0, **kwargs):
        super().__init__(n_estimators=n_estimators, max_features=max_features, **kwargs)

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        return np.mean([t.predict(x) for t in self.estimators_], axis=0)

    def _compute_oob(self, x, y):
        total, count = np.zeros(len(x)), np.zeros(len(x))
        for tree, oob in zip(self.estimators_, self._oob_masks):
            if oob.any():
                total[oob] += tree.predict(x[oob])
                count[oob] += 1
        seen = count > 0
        pred = total[seen] / count[seen]
        resid = np.sum((y[seen] - pred) ** 2)
        self.oob_score_ = float(1 - resid / np.sum((y[seen] - y[seen].mean()) ** 2))
