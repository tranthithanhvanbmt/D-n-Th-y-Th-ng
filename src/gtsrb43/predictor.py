"""Model-specific GTSRB43 image preprocessing and inference adapters."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image

from src.gtsrb43.model_loader import HogSvmRuntime


INPUT_SIZE = (64, 64)


@dataclass(frozen=True)
class RankedClass:
    class_id: int
    score: float


@dataclass(frozen=True)
class PredictionResult:
    dataset_id: str
    model_id: str
    class_id: int
    score_type: str
    confidence: float | None
    top3: tuple[RankedClass, ...]
    elapsed_seconds: float


def _resized_rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB").resize(INPUT_SIZE, resample=Image.Resampling.BILINEAR)


def preprocess_deep_cnn(image: Image.Image) -> np.ndarray:
    """Deep CNN contract: RGB bilinear 64×64 float32 in [0,1], no augmentation."""

    pixels = np.asarray(_resized_rgb(image), dtype=np.float32) / 255.0
    return pixels[np.newaxis, ...]


def preprocess_mobilenetv2(image: Image.Image) -> np.ndarray:
    """MobileNetV2 contract: provide [0,1]; model layer scales to 0..255 then preprocesses once."""

    pixels = np.asarray(_resized_rgb(image), dtype=np.float32) / 255.0
    if float(pixels.min()) < 0.0 or float(pixels.max()) > 1.0:
        raise ValueError("MobileNetV2 input must be in [0,1] before its embedded preprocess_input layer.")
    return pixels[np.newaxis, ...]


def preprocess_hog(image: Image.Image, runtime: HogSvmRuntime) -> np.ndarray:
    """Use the HOG extractor's saved grayscale/resize/HOG settings on the uploaded image."""

    config = runtime.extractor.preprocess_config
    gray = image.convert(config.convert_mode)
    resized = gray.resize(
        (config.width, config.height), resample=Image.Resampling.BILINEAR
    )
    pixels = np.asarray(resized, dtype=np.float32)
    if pixels.ndim != 2:
        raise ValueError("HOG-SVM preprocessing expected a grayscale image.")
    features = runtime.extractor.extract_hog(pixels)
    if features.shape != (runtime.model.coef_.shape[1],):
        raise ValueError(f"HOG feature shape mismatch: expected {runtime.model.coef_.shape[1]}, got {features.shape}.")
    return features[np.newaxis, :]


def _probability_result(
    model_id: str,
    output: np.ndarray,
    elapsed_seconds: float,
) -> PredictionResult:
    probabilities = np.asarray(output, dtype=np.float64).reshape(-1)
    if probabilities.shape != (43,) or not np.isfinite(probabilities).all():
        raise ValueError(f"{model_id} must return 43 finite scores; got shape {probabilities.shape}.")
    if float(probabilities.min()) < -1e-7 or not np.isclose(probabilities.sum(), 1.0, atol=1e-3):
        raise ValueError(f"{model_id} output is not a valid 43-class softmax distribution.")
    indices = np.argsort(probabilities)[::-1][:3]
    top3 = tuple(RankedClass(int(class_id), float(probabilities[class_id])) for class_id in indices)
    return PredictionResult(
        dataset_id="gtsrb43",
        model_id=model_id,
        class_id=top3[0].class_id,
        score_type="softmax_probability",
        confidence=top3[0].score,
        top3=top3,
        elapsed_seconds=float(elapsed_seconds),
    )


def predict_deep_cnn(model: tf.keras.Model, image: Image.Image) -> PredictionResult:
    start = perf_counter()
    batch = preprocess_deep_cnn(image)
    output = model(batch, training=False).numpy()[0]
    return _probability_result("deep_cnn", output, perf_counter() - start)


def predict_mobilenetv2(model: tf.keras.Model, image: Image.Image) -> PredictionResult:
    start = perf_counter()
    batch = preprocess_mobilenetv2(image)
    output = model(batch, training=False).numpy()[0]
    return _probability_result("mobilenetv2", output, perf_counter() - start)


def predict_hog_svm(runtime: HogSvmRuntime, image: Image.Image) -> PredictionResult:
    start = perf_counter()
    features = preprocess_hog(image, runtime)
    decision_scores = np.asarray(runtime.model.decision_function(features), dtype=np.float64)
    if decision_scores.ndim == 2 and decision_scores.shape[0] == 1:
        decision_scores = decision_scores[0]
    decision_scores = decision_scores.reshape(-1)
    if decision_scores.shape != (43,) or not np.isfinite(decision_scores).all():
        raise ValueError(f"HOG-SVM must return 43 finite decision scores; got {decision_scores.shape}.")
    order = np.argsort(decision_scores)[::-1][:3]
    top3 = tuple(
        RankedClass(int(runtime.class_ids[index]), float(decision_scores[index])) for index in order
    )
    return PredictionResult(
        dataset_id="gtsrb43",
        model_id="hog_svm",
        class_id=top3[0].class_id,
        score_type="decision_score",
        confidence=None,
        top3=top3,
        elapsed_seconds=float(perf_counter() - start),
    )


def predict_with_runtime(model_id: str, runtime: Any, image: Image.Image) -> PredictionResult:
    """Dispatch to a model-specific preprocessing path; never cross-use pipelines."""

    if model_id == "deep_cnn":
        return predict_deep_cnn(runtime, image)
    if model_id == "hog_svm":
        if not isinstance(runtime, HogSvmRuntime):
            raise TypeError("HOG-SVM runtime bundle is invalid.")
        return predict_hog_svm(runtime, image)
    if model_id == "mobilenetv2":
        return predict_mobilenetv2(runtime, image)
    raise ValueError(f"Unknown GTSRB43 model id: {model_id}")
