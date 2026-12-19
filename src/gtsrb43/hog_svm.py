"""Training, evaluation, and persistence helpers for HOG + LinearSVC baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import LinearSVC


@dataclass(frozen=True)
class LinearSVCConfig:
    c_value: float
    max_iter: int = 6000
    dual: str | bool = "auto"
    class_weight: str | None = "balanced"
    random_state: int = 42
    tol: float = 1e-4


@dataclass(frozen=True)
class ModelSelectionResult:
    selected_c: float
    selection_metric: str
    attempted_c_values: list[float]
    attempted_metrics: list[dict]


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, class_ids: list[int]) -> dict:
    """Compute required validation metrics."""

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=class_ids,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=class_ids,
        digits=4,
        zero_division=0,
    )

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=class_ids).tolist(),
    }
    return metrics


def fit_linear_svc(x_train: np.ndarray, y_train: np.ndarray, config: LinearSVCConfig) -> LinearSVC:
    model = LinearSVC(
        C=config.c_value,
        max_iter=config.max_iter,
        dual=config.dual,
        class_weight=config.class_weight,
        random_state=config.random_state,
        tol=config.tol,
    )
    model.fit(x_train, y_train)
    return model


def select_best_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    class_ids: list[int],
    c_values: list[float],
    random_state: int,
) -> tuple[LinearSVC, ModelSelectionResult, dict]:
    """Train multiple C candidates and choose by validation F1-macro."""

    attempts: list[dict] = []
    best_model: LinearSVC | None = None
    best_metrics: dict | None = None
    best_c: float | None = None

    for c_value in c_values:
        config = LinearSVCConfig(c_value=float(c_value), random_state=random_state)
        model = fit_linear_svc(x_train, y_train, config)
        pred = model.predict(x_val)
        metrics = evaluate_predictions(y_val, pred, class_ids)
        attempt = {
            "c_value": float(c_value),
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "f1_weighted": metrics["f1_weighted"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
        }
        attempts.append(attempt)

        if best_metrics is None:
            best_model = model
            best_metrics = metrics
            best_c = float(c_value)
            continue

        better_macro = metrics["f1_macro"] > best_metrics["f1_macro"]
        tie_and_better_acc = (
            np.isclose(metrics["f1_macro"], best_metrics["f1_macro"]) and metrics["accuracy"] > best_metrics["accuracy"]
        )
        if better_macro or tie_and_better_acc:
            best_model = model
            best_metrics = metrics
            best_c = float(c_value)

    assert best_model is not None
    assert best_metrics is not None
    assert best_c is not None

    selection = ModelSelectionResult(
        selected_c=best_c,
        selection_metric="f1_macro",
        attempted_c_values=[float(x) for x in c_values],
        attempted_metrics=attempts,
    )
    return best_model, selection, best_metrics


def measure_inference_seconds(model: LinearSVC, x_eval: np.ndarray) -> dict:
    start = perf_counter()
    y_pred = model.predict(x_eval)
    total_seconds = perf_counter() - start
    per_image = total_seconds / max(1, x_eval.shape[0])
    return {
        "predictions": y_pred,
        "total_seconds": float(total_seconds),
        "seconds_per_image": float(per_image),
        "images_per_second": float(1.0 / per_image) if per_image > 0 else None,
    }


def save_bundle(path: Path, bundle: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return joblib.load(path)


def linear_svc_config_dict(config: LinearSVCConfig) -> dict:
    data = asdict(config)
    return data
