# Decision Trees & Random Forests from Scratch

[![Tests](https://github.com/hugoenjo/decision-tree-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/hugoenjo/decision-tree-from-scratch/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)

CART decision trees (classification and regression) and random forests written **from scratch in NumPy**, then checked against scikit-learn on the same data. The split search is vectorized with sorting and cumulative sums, the forests use bootstrap sampling, random feature subsets and out-of-bag scoring, and the test suite compares the split finder against a brute-force search.

> **En resumen:** árboles de decisión CART y random forests escritos en NumPy, para clasificación y regresión. El árbol hace **exactamente las mismas predicciones** que el de scikit-learn, y el bosque llega a un **96,5 %** de precisión media en cáncer de mama (10 particiones distintas), frente al 96,1 % del de scikit-learn. La búsqueda del mejor corte está vectorizada y verificada contra una búsqueda por fuerza bruta. **21 tests** en GitHub Actions.

## Results

**Classification — Breast Cancer Wisconsin** (569 tumours, 30 features, malignant vs. benign).
Mean test accuracy over **10 different random splits** (60 / 20 / 20), because one split of 114 test tumours is too small to rank models reliably:

| Model | Test accuracy (mean ± std) | Fit time |
|---|---|---|
| **Random forest, from scratch** (100 trees) | **96.5 % ± 1.0** | 1.2 s |
| Random forest, scikit-learn (100 trees) | 96.1 % ± 1.5 | 0.2 s |
| Decision tree, from scratch (depth 3) | 93.7 % ± 1.9 | 35 ms |
| Decision tree, scikit-learn (depth 3) | 93.7 % ± 1.8 | 4 ms |

The tree depth (3) was chosen on the validation set of the main split. The from-scratch tree makes **exactly the same predictions** as scikit-learn's on every split; the forests differ only in their random draws. scikit-learn is faster because its trees are written in Cython.

**Regression — Diabetes** (442 patients, 10 features), main split:

| Model | Validation MSE | Test R² |
|---|---|---|
| **Random forest, from scratch** (200 trees) | **2716** | **0.47** |
| Random forest, scikit-learn (200 trees) | 2761 | 0.46 |
| Decision tree, from scratch (depth 3) | 3290 | 0.38 |
| Decision tree, scikit-learn (depth 3) | 3290 | 0.38 |

Diabetes progression is hard to predict from these 10 features; R² ≈ 0.45 is in line with what linear models reach on this dataset.

| A single tree overfits as it grows | More trees make the forest steadier |
|---|---|
| ![Depth sweep](results/figures/depth_sweep.png) | ![Forest size](results/figures/forest_size.png) |

The unlimited tree reaches 100 % training accuracy from depth 6 onwards while validation accuracy stays flat. The out-of-bag accuracy of the forest (94.7 %) is almost identical to its accuracy on the held-out test set (94.7 %, 6 errors out of 114), which is the point of OOB scoring: a validation estimate without setting data aside.

**Decision boundaries** on a noisy two-moons dataset:

![Decision boundaries](results/figures/decision_boundaries.png)

A shallow tree can only draw a few axis-aligned rectangles. An unlimited tree carves out tiny regions around individual noisy points. Averaging 100 randomized trees gives a smoother boundary with graded probabilities.

| Feature importance | Confusion matrix (test set) |
|---|---|
| ![Feature importance](results/figures/feature_importance.png) | ![Confusion matrix](results/figures/confusion_matrix.png) |

Both implementations agree that **worst concave points** is the most informative feature. *Radius, perimeter and area* measure almost the same thing (correlations of 0.98–0.99), so each forest spreads the credit between them differently depending on its random draws — impurity-based importances should not be over-read for correlated features.

The selected depth-3 tree is small enough to read; it is saved in [`results/tree.txt`](results/tree.txt) (class 0 = malignant, 1 = benign):

```text
|--- worst concave points <= 0.15
|   |--- worst area <= 929.80
|   |   |--- ...
|   |   |   |--- class: 1  (n=188)
|--- worst concave points >  0.15
|   |--- mean radius >  11.03
|   |   |--- ...
|   |   |   |--- class: 0  (n=111)
```

*All numbers come from `python -m decision_tree.experiment`; they are saved in [`results/metrics.json`](results/metrics.json). Times depend on the machine.*

## What is implemented

| Component | File | Details |
|---|---|---|
| Impurity | `tree.py` | Gini, entropy (bits), variance for regression |
| Split search | `tree.py` | Sort once per feature, `cumsum` of class counts (or of y and y²), impurity of every cut at once — O(n log n) per feature |
| Trees | `tree.py` | `DecisionTreeClassifier`, `DecisionTreeRegressor`: `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `min_impurity_decrease`, feature importances, `export_text` |
| Forests | `forest.py` | `RandomForestClassifier`, `RandomForestRegressor`: bootstrap samples, random feature subsets per split, probability averaging, out-of-bag score |
| Metrics | `metrics.py` | Accuracy, confusion matrix, MSE, R² |
| Experiment | `experiment.py`, `plots.py` | Depth and forest-size sweeps, 10-split comparison with scikit-learn, regression, figures |

scikit-learn is used **only** to load and split the datasets and as the reference to compare against.

## How the split search works

For one feature, sort the samples by that feature. A cut after position *i* puts the first *i* samples on the left. With the labels one-hot encoded as a matrix `Y`:

```text
left_counts  = cumsum(Y)[i]                  class counts left of every cut
right_counts = total_counts − left_counts
gini(counts) = 1 − Σ_k (counts_k / n)²
score(i)     = (n_left · gini(left) + n_right · gini(right)) / n
```

All scores come out of a handful of array operations, cuts between equal values are masked out, and the threshold is the midpoint between the two neighbouring values (as in scikit-learn). For regression the same trick works with running sums: `SSE = Σy² − (Σy)² / n` for each side.

## Testing

21 unit tests, run on every push with GitHub Actions:

- **Split search:** a depth-1 tree picks the same feature and threshold as a brute-force search over every possible threshold (with tied values), for Gini and entropy; the regression stump matches scikit-learn.
- **Agreement with scikit-learn:** ≥ 95 % identical validation predictions at depths 1, 2, 3 and 5.
- **Trees:** an unlimited tree fits the training data perfectly, `max_depth` and `min_samples_leaf` are respected, a piecewise-constant function is learned exactly with 3 leaves, string labels work.
- **Forests:** the forest beats an unpruned tree on average over 5 splits, the OOB score is within 5 points of validation accuracy, a bootstrap sample that misses a class is handled, the same seed gives the same forest.

## Run it

```bash
git clone https://github.com/hugoenjo/decision-tree-from-scratch.git
cd decision-tree-from-scratch
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the experiments and regenerate all results and figures (about 30 seconds):

```bash
PYTHONPATH=src python -m decision_tree.experiment
```

Run the tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

On Windows PowerShell, run `$env:PYTHONPATH = "src"` first and drop the `PYTHONPATH=src` prefix.

Use the library directly:

```python
from decision_tree import RandomForestClassifier, export_text, DecisionTreeClassifier
from decision_tree.data import load_classification

splits = load_classification()
x_train, y_train = splits["train"]
forest = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42)
forest.fit(x_train, y_train)
print(forest.oob_score_, forest.predict(splits["test"][0][:5]))

tree = DecisionTreeClassifier(max_depth=2).fit(x_train, y_train)
print(export_text(tree, splits["feature_names"]))
```

## Project structure

```text
decision-tree-from-scratch/
├── src/decision_tree/
│   ├── tree.py
│   ├── forest.py
│   ├── metrics.py
│   ├── data.py
│   ├── plots.py
│   └── experiment.py
├── tests/
├── results/
│   ├── metrics.json
│   ├── tree.txt
│   └── figures/
└── requirements.txt
```

## Qué aprendí

Que la forma directa de buscar el mejor corte, probar cada umbral uno por uno, es demasiado lenta, y que ordenando una vez y usando sumas acumuladas salen todos los cortes de golpe. Para estar seguro de que la versión rápida era correcta, la comparé con una búsqueda por fuerza bruta. También vi en la práctica cómo un árbol sin límite memoriza el entrenamiento y cómo promediar muchos árboles aleatorios lo corrige. Y que con 114 tumores de test una sola partición no basta para decidir qué modelo es mejor, por eso doy la media de 10.

## Limitations and next steps

- Pure Python recursion: 6–9× slower than scikit-learn's Cython trees. Fitting the trees of a forest in parallel would be the easy win.
- No cost-complexity pruning (`ccp_alpha`) and no native handling of missing values or categorical features.
- Next step: **gradient boosting** on top of `DecisionTreeRegressor`, fitting each new tree to the residuals of the ensemble.

## Author

**Hugo Enjo** · [GitHub profile](https://github.com/hugoenjo)
