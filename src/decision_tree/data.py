"""Dataset loading and train / validation / test splits.

Both datasets ship with scikit-learn, so nothing is downloaded.
"""

from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split


def _split(x, y, seed, stratify):
    """60 % train, 20 % validation, 20 % test."""
    x_tmp, x_test, y_tmp, y_test = train_test_split(
        x, y, test_size=0.2, random_state=seed, stratify=y if stratify else None)
    x_train, x_val, y_train, y_val = train_test_split(
        x_tmp, y_tmp, test_size=0.25, random_state=seed, stratify=y_tmp if stratify else None)
    return {"train": (x_train, y_train), "val": (x_val, y_val), "test": (x_test, y_test)}


def load_classification(seed=42):
    """Breast Cancer Wisconsin: 569 tumours, 30 features, malignant (0) / benign (1)."""
    data = load_breast_cancer()
    splits = _split(data.data, data.target, seed, stratify=True)
    splits["feature_names"] = list(data.feature_names)
    splits["class_names"] = list(data.target_names)
    return splits


def load_regression(seed=42):
    """Diabetes: 442 patients, 10 features, disease progression after one year."""
    data = load_diabetes()
    splits = _split(data.data, data.target, seed, stratify=False)
    splits["feature_names"] = list(data.feature_names)
    return splits
