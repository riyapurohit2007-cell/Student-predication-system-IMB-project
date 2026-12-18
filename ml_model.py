"""Pure-Python Student Performance Prediction pipeline using Ridge Regression.

Trains and evaluates two Ridge Regression models on student_data.csv:
1. 'with_grades': uses all student attributes including G1 and G2 period grades.
2. 'early_warning': uses demographic, family, and study attributes without G1/G2.
"""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Any

NUMERIC_BASE_FEATURES = [
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
]

GRADE_FEATURES = ["G1", "G2"]

BINARY_FEATURES: dict[str, tuple[str, str]] = {
    "school": ("GP", "MS"),
    "sex": ("F", "M"),
    "address": ("R", "U"),
    "famsize": ("LE3", "GT3"),
    "Pstatus": ("A", "T"),
    "schoolsup": ("no", "yes"),
    "famsup": ("no", "yes"),
    "paid": ("no", "yes"),
    "activities": ("no", "yes"),
    "nursery": ("no", "yes"),
    "higher": ("no", "yes"),
    "internet": ("no", "yes"),
    "romantic": ("no", "yes"),
}

CATEGORICAL_FEATURES: dict[str, list[str]] = {
    "Mjob": ["at_home", "health", "other", "services", "teacher"],
    "Fjob": ["at_home", "health", "other", "services", "teacher"],
    "reason": ["course", "home", "other", "reputation"],
    "guardian": ["father", "mother", "other"],
}

PASS_THRESHOLD = 10.0
ALPHA_GRID = [0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0]


def load_dataset(csv_path: str | Path) -> list[dict[str, str]]:
    """Load student records from a CSV file."""
    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_feature_names(include_grades: bool) -> list[str]:
    """Return the ordered list of encoded feature names."""
    names = list(NUMERIC_BASE_FEATURES)
    if include_grades:
        names.extend(GRADE_FEATURES)
    for col in BINARY_FEATURES:
        names.append(col)
    for col, categories in CATEGORICAL_FEATURES.items():
        for cat in categories:
            names.append(f"{col}={cat}")
    return names


def encode_row(row: dict[str, Any], include_grades: bool) -> list[float]:
    """Convert a raw student dict into a numeric feature vector."""
    vec: list[float] = []
    numeric_cols = list(NUMERIC_BASE_FEATURES)
    if include_grades:
        numeric_cols.extend(GRADE_FEATURES)

    for col in numeric_cols:
        vec.append(float(row[col]))

    for col, (_, pos_val) in BINARY_FEATURES.items():
        val = str(row[col]).strip()
        vec.append(1.0 if val == pos_val else 0.0)

    for col, categories in CATEGORICAL_FEATURES.items():
        val = str(row[col]).strip()
        for cat in categories:
            vec.append(1.0 if val == cat else 0.0)

    return vec


def _compute_scaler(matrix: list[list[float]]) -> tuple[list[float], list[float]]:
    """Compute column-wise mean and standard deviation on training data."""
    n_rows = len(matrix)
    n_cols = len(matrix[0])
    means = [sum(row[j] for row in matrix) / n_rows for j in range(n_cols)]
    stds: list[float] = []
    for j in range(n_cols):
        var = sum((row[j] - means[j]) ** 2 for row in matrix) / n_rows
        std = math.sqrt(var)
        stds.append(std if std > 1e-12 else 1.0)
    return means, stds


def _standardize(
    matrix: list[list[float]], means: list[float], stds: list[float]
) -> list[list[float]]:
    """Apply z-score standardization using precomputed means and stds."""
    return [
        [(row[j] - means[j]) / stds[j] for j in range(len(row))]
        for row in matrix
    ]


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve Ax = b via Gaussian elimination with partial pivoting."""
    n = len(b)
    aug = [a[i][:] + [b[i]] for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            raise ValueError("Singular matrix encountered while fitting Ridge model.")
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pivot

        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


def _fit_ridge(
    x_std: list[list[float]], y: list[float], alpha: float
) -> tuple[float, list[float]]:
    """Fit closed-form Ridge regression on standardized features."""
    n_rows = len(x_std)
    n_cols = len(x_std[0])
    intercept = sum(y) / n_rows
    y_centered = [val - intercept for val in y]

    # Build X^T X + alpha * I
    xtx = [[0.0] * n_cols for _ in range(n_cols)]
    xty = [0.0] * n_cols

    for row, target in zip(x_std, y_centered):
        for i in range(n_cols):
            xi = row[i]
            if xi == 0.0:
                continue
            xty[i] += xi * target
            for j in range(i, n_cols):
                xtx[i][j] += xi * row[j]

    for i in range(n_cols):
        for j in range(i):
            xtx[i][j] = xtx[j][i]
        xtx[i][i] += alpha

    weights = _solve_linear_system(xtx, xty)
    return intercept, weights


def _predict_batch(
    x_std: list[list[float]], intercept: float, weights: list[float]
) -> list[float]:
    """Predict clamped G3 scores for standardized rows."""
    preds: list[float] = []
    for row in x_std:
        raw = intercept + sum(val * w for val, w in zip(row, weights))
        preds.append(max(0.0, min(20.0, raw)))
    return preds


def compute_metrics(y_true: list[float], y_pred: list[float]) -> dict[str, float]:
    """Compute regression and pass/fail classification metrics."""
    n = len(y_true)
    errors = [pred - actual for actual, pred in zip(y_true, y_pred)]
    mae = sum(abs(e) for e in errors) / n
    rmse = math.sqrt(sum(e * e for e in errors) / n)

    mean_y = sum(y_true) / n
    ss_tot = sum((actual - mean_y) ** 2 for actual in y_true)
    ss_res = sum(e * e for e in errors)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    correct_pass = sum(
        1
        for actual, pred in zip(y_true, y_pred)
        if (actual >= PASS_THRESHOLD) == (pred >= PASS_THRESHOLD)
    )
    pass_acc = correct_pass / n

    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r2": round(r2, 3),
        "pass_accuracy": round(pass_acc, 3),
    }


def _select_best_alpha(
    x_train: list[list[float]], y_train: list[float], folds: int = 5
) -> float:
    """Pick the Ridge regularization alpha minimizing k-fold CV RMSE."""
    n = len(x_train)
    fold_size = n // folds
    best_alpha = ALPHA_GRID[0]
    best_rmse = float("inf")

    for alpha in ALPHA_GRID:
        fold_rmses: list[float] = []
        for k in range(folds):
            val_start = k * fold_size
            val_end = (k + 1) * fold_size if k < folds - 1 else n

            x_tr = x_train[:val_start] + x_train[val_end:]
            y_tr = y_train[:val_start] + y_train[val_end:]
            x_va = x_train[val_start:val_end]
            y_va = y_train[val_start:val_end]

            means, stds = _compute_scaler(x_tr)
            x_tr_std = _standardize(x_tr, means, stds)
            x_va_std = _standardize(x_va, means, stds)

            intercept, weights = _fit_ridge(x_tr_std, y_tr, alpha)
            preds = _predict_batch(x_va_std, intercept, weights)
            fold_rmses.append(compute_metrics(y_va, preds)["rmse"])

        avg_rmse = sum(fold_rmses) / len(fold_rmses)
        if avg_rmse < best_rmse:
            best_rmse = avg_rmse
            best_alpha = alpha

    return best_alpha


def train_single_model(
    rows: list[dict[str, str]],
    include_grades: bool,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Train, cross-validate, and evaluate a Ridge Regression model."""
    indices = list(range(len(rows)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    split_idx = int(len(rows) * (1.0 - test_ratio))
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]

    x_all = [encode_row(row, include_grades) for row in rows]
    y_all = [float(row["G3"]) for row in rows]

    x_train = [x_all[i] for i in train_idx]
    y_train = [y_all[i] for i in train_idx]
    x_test = [x_all[i] for i in test_idx]
    y_test = [y_all[i] for i in test_idx]

    best_alpha = _select_best_alpha(x_train, y_train, folds=5)

    # Evaluate on held-out test set using training-only statistics
    tr_means, tr_stds = _compute_scaler(x_train)
    tr_intercept, tr_weights = _fit_ridge(
        _standardize(x_train, tr_means, tr_stds), y_train, best_alpha
    )
    test_preds = _predict_batch(
        _standardize(x_test, tr_means, tr_stds), tr_intercept, tr_weights
    )
    test_metrics = compute_metrics(y_test, test_preds)

    # Refit final deployment model on the full dataset using the CV-selected alpha
    full_means, full_stds = _compute_scaler(x_all)
    full_intercept, full_weights = _fit_ridge(
        _standardize(x_all, full_means, full_stds), y_all, best_alpha
    )

    feature_names = build_feature_names(include_grades)
    top_features = sorted(
        (
            {"feature": name, "weight": round(weight, 4)}
            for name, weight in zip(feature_names, full_weights)
        ),
        key=lambda item: abs(item["weight"]),
        reverse=True,
    )[:10]

    return {
        "include_grades": include_grades,
        "alpha": best_alpha,
        "train_size": len(x_train),
        "test_size": len(x_test),
        "metrics": test_metrics,
        "feature_names": feature_names,
        "means": full_means,
        "stds": full_stds,
        "intercept": full_intercept,
        "weights": full_weights,
        "top_features": top_features,
    }


def _dataset_summary(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Compute high-level dataset statistics for display."""
    g3_vals = [float(r["G3"]) for r in rows]
    pass_count = sum(1 for v in g3_vals if v >= PASS_THRESHOLD)
    return {
        "total_students": len(rows),
        "avg_g3": round(sum(g3_vals) / len(g3_vals), 2),
        "min_g3": int(min(g3_vals)),
        "max_g3": int(max(g3_vals)),
        "pass_rate": round(pass_count / len(rows) * 100, 1),
    }


def train_and_save(
    csv_path: str | Path = "student_data.csv",
    artifact_path: str | Path = "model_artifacts.json",
) -> dict[str, Any]:
    """Train both models from CSV and save artifacts to JSON."""
    rows = load_dataset(csv_path)
    bundle = {
        "dataset_summary": _dataset_summary(rows),
        "models": {
            "with_grades": train_single_model(rows, include_grades=True),
            "early_warning": train_single_model(rows, include_grades=False),
        },
    }
    with open(artifact_path, mode="w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)
    return bundle


def load_artifacts(artifact_path: str | Path = "model_artifacts.json") -> dict[str, Any]:
    """Load trained model bundle from disk."""
    with open(artifact_path, mode="r", encoding="utf-8") as f:
        return json.load(f)


def grade_band(score: float) -> str:
    """Map a 0-20 grade score to a human-readable performance band."""
    if score >= 16.0:
        return "Excellent"
    if score >= 14.0:
        return "Very Good"
    if score >= 12.0:
        return "Good"
    if score >= PASS_THRESHOLD:
        return "Sufficient"
    return "At Risk"


def predict_student(
    student: dict[str, Any],
    bundle: dict[str, Any],
    mode: str = "with_grades",
) -> dict[str, Any]:
    """Predict G3 score, pass/fail status, and top feature contributions."""
    if mode not in bundle["models"]:
        raise ValueError(f"Unknown model mode: {mode}")

    model = bundle["models"][mode]
    include_grades = bool(model["include_grades"])
    vec = encode_row(student, include_grades=include_grades)

    means = model["means"]
    stds = model["stds"]
    weights = model["weights"]
    intercept = model["intercept"]

    x_std = [(val - m) / s for val, m, s in zip(vec, means, stds)]
    contributions = [x_i * w_i for x_i, w_i in zip(x_std, weights)]
    raw_score = intercept + sum(contributions)
    score = round(max(0.0, min(20.0, raw_score)), 2)

    ranked_factors = sorted(
        (
            {
                "feature": name,
                "contribution": round(contrib, 3),
            }
            for name, contrib in zip(model["feature_names"], contributions)
        ),
        key=lambda item: abs(item["contribution"]),
        reverse=True,
    )[:6]

    return {
        "mode": mode,
        "predicted_g3": score,
        "pass_fail": "Pass" if score >= PASS_THRESHOLD else "Fail",
        "grade_band": grade_band(score),
        "top_factors": ranked_factors,
    }
