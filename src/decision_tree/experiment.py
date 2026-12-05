"""Run every experiment, then save results/metrics.json and the figures.

    PYTHONPATH=src python -m decision_tree.experiment

Model choices are made on validation data only; each test set is used once.
"""

import json
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import RandomForestClassifier as SkForestClassifier
from sklearn.ensemble import RandomForestRegressor as SkForestRegressor
from sklearn.tree import DecisionTreeClassifier as SkTreeClassifier
from sklearn.tree import DecisionTreeRegressor as SkTreeRegressor

from . import plots
from .data import load_classification, load_regression
from .forest import RandomForestClassifier, RandomForestRegressor
from .metrics import accuracy, confusion_matrix, mse, r2
from .tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

SEED = 42
RESULTS = Path("results")
FIGURES = RESULTS / "figures"


def timed_fit(model, x, y):
    start = time.perf_counter()
    model.fit(x, y)
    return model, time.perf_counter() - start


def classification(metrics):
    splits = load_classification(SEED)
    (x, y), (x_val, y_val), (x_test, y_test) = splits["train"], splits["val"], splits["test"]
    names = splits["feature_names"]

    # 1. Depth of a single tree, chosen on validation.
    depths = [1, 2, 3, 4, 5, 6, 8, 10, None]
    train_acc, val_acc = [], []
    for d in depths:
        tree = DecisionTreeClassifier(max_depth=d).fit(x, y)
        train_acc.append(accuracy(y, tree.predict(x)))
        val_acc.append(accuracy(y_val, tree.predict(x_val)))
    best_depth = depths[int(np.argmax(val_acc))]
    plots.depth_sweep(depths, train_acc, val_acc, best_depth, FIGURES / "depth_sweep.png")
    best_tree = DecisionTreeClassifier(max_depth=best_depth).fit(x, y)
    (RESULTS / "tree.txt").write_text(export_text(best_tree, names) + "\n")
    print(f"best depth on validation: {best_depth} ({max(val_acc):.3f})")

    # 2. Number of trees in the forest.
    sizes = [1, 2, 5, 10, 25, 50, 100, 200]
    forest_val, forest_oob = [], []
    for n in sizes:
        forest = RandomForestClassifier(n, oob_score=True, random_state=SEED).fit(x, y)
        forest_val.append(accuracy(y_val, forest.predict(x_val)))
        forest_oob.append(forest.oob_score_)
    plots.forest_size(sizes, forest_val, forest_oob, max(val_acc), FIGURES / "forest_size.png")

    # 3. Same comparison on 10 different random splits: one split of 114
    #    validation tumours is too small to rank models reliably.
    models = {
        "tree_from_scratch": lambda s: DecisionTreeClassifier(max_depth=best_depth),
        "tree_sklearn": lambda s: SkTreeClassifier(max_depth=best_depth, random_state=s),
        "forest_from_scratch": lambda s: RandomForestClassifier(100, random_state=s),
        "forest_sklearn": lambda s: SkForestClassifier(100, random_state=s),
    }
    repeated = {name: {"test_accuracy": [], "fit_seconds": []} for name in models}
    for s in range(10):
        sp = load_classification(seed=s)
        (xs, ys), (xt, yt) = sp["train"], sp["test"]
        for name, make in models.items():
            model, seconds = timed_fit(make(s), xs, ys)
            repeated[name]["test_accuracy"].append(accuracy(yt, model.predict(xt)))
            repeated[name]["fit_seconds"].append(seconds)
    summary = {name: {"mean_accuracy": float(np.mean(r["test_accuracy"])),
                      "std_accuracy": float(np.std(r["test_accuracy"])),
                      "mean_fit_seconds": float(np.mean(r["fit_seconds"]))}
               for name, r in repeated.items()}
    for name, r in summary.items():
        print(f"{name:22s} {r['mean_accuracy']:.3f} ± {r['std_accuracy']:.3f}"
              f"   fit {r['mean_fit_seconds'] * 1000:.0f} ms")

    # 4. Final model on the main split, test set used once.
    forest = RandomForestClassifier(100, oob_score=True, random_state=SEED).fit(x, y)
    sk_forest = SkForestClassifier(100, random_state=SEED).fit(x, y)
    test_pred = forest.predict(x_test)
    matrix = confusion_matrix(y_test, test_pred, labels=[0, 1])
    plots.confusion(matrix, splits["class_names"], FIGURES / "confusion_matrix.png")
    plots.feature_importance(names, forest.feature_importances_,
                             sk_forest.feature_importances_, FIGURES / "feature_importance.png")

    metrics["classification"] = {
        "dataset": "breast_cancer (569 samples, 30 features)",
        "split_sizes": {k: len(splits[k][1]) for k in ("train", "val", "test")},
        "depth_sweep": {str(d): {"train": a, "val": b}
                        for d, a, b in zip(depths, train_acc, val_acc)},
        "selected_depth": best_depth,
        "forest_size_sweep": {str(n): {"val": v, "oob": o}
                              for n, v, o in zip(sizes, forest_val, forest_oob)},
        "repeated_10_splits": summary,
        "final_forest": {"test_accuracy": accuracy(y_test, test_pred),
                         "oob_accuracy": forest.oob_score_,
                         "confusion_matrix": matrix.tolist(),
                         "top_features": [names[i] for i in
                                          np.argsort(forest.feature_importances_)[::-1][:5]]},
    }


def regression(metrics):
    splits = load_regression(SEED)
    (x, y), (x_val, y_val), (x_test, y_test) = splits["train"], splits["val"], splits["test"]

    depth_val = {}
    for d in [1, 2, 3, 4, 5, 6, 8, None]:
        depth_val[d] = mse(y_val, DecisionTreeRegressor(max_depth=d, min_samples_leaf=5)
                           .fit(x, y).predict(x_val))
    best_depth = min(depth_val, key=depth_val.get)

    candidates = {
        "tree_from_scratch": DecisionTreeRegressor(max_depth=best_depth, min_samples_leaf=5),
        "tree_sklearn": SkTreeRegressor(max_depth=best_depth, min_samples_leaf=5, random_state=SEED),
        "forest_from_scratch": RandomForestRegressor(200, max_features=0.33, min_samples_leaf=5,
                                                     random_state=SEED),
        "forest_sklearn": SkForestRegressor(200, max_features=0.33, min_samples_leaf=5,
                                            random_state=SEED),
    }
    results = {}
    for name, model in candidates.items():
        model.fit(x, y)
        results[name] = {"val_mse": mse(y_val, model.predict(x_val)),
                         "test_r2": r2(y_test, model.predict(x_test))}
        print(f"{name:22s} val MSE {results[name]['val_mse']:.0f}  test R² {results[name]['test_r2']:.3f}")

    metrics["regression"] = {
        "dataset": "diabetes (442 samples, 10 features)",
        "depth_sweep_val_mse": {str(d): v for d, v in depth_val.items()},
        "selected_depth": best_depth,
        "models": results,
    }


def boundaries():
    x, y = make_moons(n_samples=300, noise=0.3, random_state=SEED)
    models = [("Tree, max_depth = 3", DecisionTreeClassifier(max_depth=3).fit(x, y)),
              ("Tree, unlimited depth", DecisionTreeClassifier().fit(x, y)),
              ("Random forest, 100 trees",
               RandomForestClassifier(100, max_features=1, random_state=SEED).fit(x, y))]
    plots.decision_boundaries(x, y, models, FIGURES / "decision_boundaries.png")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    metrics = {"seed": SEED}
    classification(metrics)
    regression(metrics)
    boundaries()
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"saved {RESULTS / 'metrics.json'} and figures in {FIGURES}")


if __name__ == "__main__":
    main()
