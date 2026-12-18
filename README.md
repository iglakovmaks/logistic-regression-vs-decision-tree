# Logistic regression vs. a decision tree

[Read the article and try the interactive plot](https://iglakov.ru/blog/logistic-regression-vs-decision-tree/)

Can one straight line separate two noisy crescents? Both models get the same two features, 600 training rows and 200 held-out examples. Each class contributes 100 test points. Class 1 is positive.

![Test points on top of the fitted decision regions](boundaries.png)

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 90.50% | 93.55% | 87.00% | 90.16% |
| Decision tree | 95.50% | 96.91% | 94.00% | 95.43% |

## Reproduce the experiment

From the repository root with Python 3.13 on macOS or Linux, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py
```

- [moons.csv](moons.csv) contains the synthetic features, binary labels and assigned split. The script regenerates it with [make_moons](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_moons.html), noise 0.22 and seed 42. The split is stratified with the same seed.
- [results.json](results.json) contains the metrics, confusion matrices (actual rows, predicted columns, class order 0 then 1) and a repeat on 30 fresh datasets.
- [figure.json](figure.json) stores the test points, line coefficients and positive leaf rectangles used by the article. The script checks the rectangles against the fitted tree and renders [boundaries.png](boundaries.png).

The logistic model uses L2 regularization with C = 1. The tree uses Gini impurity, depth at most four and at least five samples per leaf. No testing examples enter training. On seeds 0 through 29, mean test accuracy was 86.10% for logistic regression and 90.38% for the tree. The generator favors nonlinear boundaries. Try replacing it with two Gaussian blobs to test a different assumption.
