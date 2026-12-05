"""Figures for the experiment. Every function saves one PNG."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, GREY = "#2a6fdb", "#e8833a", "#8a8a8a"


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def depth_sweep(depths, train_acc, val_acc, best_depth, path):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    labels = [str(d) for d in depths]
    ax.plot(labels, train_acc, "o-", color=BLUE, label="train")
    ax.plot(labels, val_acc, "o-", color=ORANGE, label="validation")
    ax.axvline(labels.index(str(best_depth)), color=GREY, ls="--", lw=1,
               label=f"selected depth = {best_depth}")
    ax.set(xlabel="max_depth (None = unlimited)", ylabel="accuracy",
           title="Single tree: deeper fits the training set, not new data")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, path)


def forest_size(sizes, val_acc, oob_acc, tree_val_acc, path):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(sizes, val_acc, "o-", color=ORANGE, label="validation accuracy")
    ax.plot(sizes, oob_acc, "s--", color=BLUE, label="out-of-bag accuracy")
    ax.axhline(tree_val_acc, color=GREY, ls=":", label="best single tree (validation)")
    ax.set_xscale("log")
    ax.set(xlabel="number of trees", ylabel="accuracy",
           title="Random forest: more trees, steadier predictions")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, path)


def feature_importance(names, ours, sklearn, path, top=10):
    order = np.argsort(ours)[::-1][:top][::-1]
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.barh(y + 0.2, ours[order], height=0.4, color=BLUE, label="from scratch")
    ax.barh(y - 0.2, sklearn[order], height=0.4, color=ORANGE, label="scikit-learn")
    ax.set_yticks(y, [names[i] for i in order])
    ax.set(xlabel="mean decrease in impurity",
           title=f"Random forest: top {top} features")
    ax.legend(loc="lower right")
    _save(fig, path)


def decision_boundaries(x, y, models, path):
    """models: list of (title, fitted classifier)."""
    pad = 0.5
    xx, yy = np.meshgrid(np.linspace(x[:, 0].min() - pad, x[:, 0].max() + pad, 300),
                         np.linspace(x[:, 1].min() - pad, x[:, 1].max() + pad, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8))
    for ax, (title, model) in zip(axes, models):
        proba = model.predict_proba(grid)[:, 1].reshape(xx.shape)
        ax.contourf(xx, yy, proba, levels=20, cmap="RdBu_r", alpha=0.75, vmin=0, vmax=1)
        ax.scatter(x[:, 0], x[:, 1], c=y, cmap="RdBu_r", edgecolor="k", s=14, lw=0.4)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    _save(fig, path)


def confusion(matrix, class_names, path):
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(matrix, cmap="Blues")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, matrix[i, j], ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set(xlabel="predicted", ylabel="true", title="Random forest, test set")
    _save(fig, path)
