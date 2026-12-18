"""Fit two classifiers on the same crescents and export all article figures."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).parent
BOUNDS = (-2, 3, -1.5, 2)
SEED = 42


def dataset():
    X, y = make_moons(n_samples=800, noise=0.22, random_state=SEED)
    train, test = train_test_split(np.arange(len(y)), test_size=0.25,
                                   stratify=y, random_state=SEED)
    with (ROOT / "moons.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["x1", "x2", "label", "split"])
        for split, indices in [("train", train), ("test", test)]:
            for i in indices:
                writer.writerow([*X[i], y[i], split])
    return X[train], X[test], y[train], y[test]


def evaluate(model, X, y):
    predictions = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions)),
        "recall": float(recall_score(y, predictions)),
        "f1": float(f1_score(y, predictions)),
        "confusion": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
    }


def leaves(tree, bounds=BOUNDS, node=0):
    """Export the exact rectangles assigned to class 1 for the web figure."""
    left, right = tree.children_left[node], tree.children_right[node]
    if left == right:
        if tree.value[node, 0].argmax() == 1:
            yield list(bounds)
        return
    lo, hi = list(bounds), list(bounds)
    axis = 2 * tree.feature[node]
    lo[axis + 1] = hi[axis] = float(tree.threshold[node])
    yield from leaves(tree, lo, left)
    yield from leaves(tree, hi, right)


def plot(models, X, y):
    x0, x1, y0, y1 = BOUNDS
    xx, yy = np.meshgrid(np.linspace(x0, x1, 600), np.linspace(y0, y1, 420))
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, (name, model) in zip(axes, models.items()):
        z = model.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, z, levels=[-0.5, 0.5, 1.5], colors=["#e1e6ff", "#ffebdf"])
        ax.contour(xx, yy, z, levels=[0.5], colors="#202136", linewidths=1.5)
        for label, color, marker in [(0, "#263bcc", "o"), (1, "#cf491b", "^")]:
            points = X[y == label]
            ax.scatter(*points.T, c=color, marker=marker, edgecolor="white",
                       linewidth=0.6, s=30, label=f"Class {label}")
        ax.set(title=f"{name} · {model.score(X, y):.1%} test accuracy",
               xlabel="x₁", ylabel="x₂", aspect="equal")
        ax.legend(frameon=False, loc="upper right")
    fig.savefig(ROOT / "boundaries.png", dpi=180)
    plt.close(fig)


def repeat(models):
    """Check how often the result holds on independent draws of the same size."""
    rows = []
    for seed in range(30):
        X, y = make_moons(n_samples=800, noise=0.22, random_state=seed)
        train, test = train_test_split(np.arange(len(y)), test_size=0.25,
                                       stratify=y, random_state=seed)
        rows.append([clone(m).fit(X[train], y[train]).score(X[test], y[test])
                     for m in models.values()])
    scores = np.asarray(rows)
    return {
        "seeds": [0, 29],
        "mean_accuracy": dict(zip(models, scores.mean(axis=0).tolist())),
        "tree_wins": int(np.sum(scores[:, 1] > scores[:, 0])),
        "ties": int(np.sum(scores[:, 1] == scores[:, 0])),
    }


def main():
    X_train, X_test, y_train, y_test = dataset()
    logistic = LogisticRegression(C=1.0, max_iter=1000)
    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=SEED)
    models = {"Logistic regression": logistic, "Decision tree": tree}
    scores = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        scores[name] = evaluate(model, X_test, y_test)
        scores[name]["train_accuracy"] = model.score(X_train, y_train)

    scores["repeat"] = repeat(models)

    # Verify the exported geometry against every test prediction.
    rectangles = list(leaves(tree.tree_))
    inside = [any(l < x <= r and b < y <= t for l, r, b, t in rectangles)
              for x, y in X_test]
    np.testing.assert_array_equal(inside, tree.predict(X_test))
    figure = {
        "bounds": BOUNDS,
        "points": np.column_stack((X_test.round(6), y_test)).tolist(),
        "linear": [*logistic.coef_[0], logistic.intercept_[0]],
        "rectangles": rectangles,
    }
    plot(models, X_test, y_test)
    for name, data in [("results", scores), ("figure", figure)]:
        (ROOT / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
