"""MobileNetV2 transfer-learning pipeline for the DT10 GTSRB43 task."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.gtsrb43.deep_cnn import ImageDatasetConfig


@dataclass(frozen=True)
class MobileNetV2Config:
    image_size: int = 64
    num_classes: int = 43
    alpha: float = 1.0
    head_units: int = 128
    dropout_rate: float = 0.25
    fine_tune_last_layers: int = 30
    imagenet_weights: str | None = "imagenet"


@dataclass(frozen=True)
class AugmentationConfig:
    rotation_factor: float = 0.03
    translation_factor: float = 0.05
    zoom_factor: float = 0.10
    contrast_factor: float = 0.10
    value_range: tuple[float, float] = (0.0, 1.0)


@tf.keras.utils.register_keras_serializable(package="dt10")
class MobileNetV2Preprocess(tf.keras.layers.Layer):
    """Convert unit-scaled RGB input to the 0..255 contract, then preprocess to [-1, 1]."""

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        pixels_0_255 = tf.cast(inputs, tf.float32) * 255.0
        return tf.keras.applications.mobilenet_v2.preprocess_input(pixels_0_255)


def set_seed(seed: int) -> None:
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def build_augmentation_layers(config: AugmentationConfig, seed: int) -> tf.keras.Sequential:
    """Augment unit-range RGB images only while training; no horizontal/vertical flips."""

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(
                factor=config.rotation_factor, fill_mode="reflect", seed=seed, name="rotation"
            ),
            tf.keras.layers.RandomTranslation(
                height_factor=config.translation_factor,
                width_factor=config.translation_factor,
                fill_mode="reflect",
                seed=seed,
                name="translation",
            ),
            tf.keras.layers.RandomZoom(
                height_factor=(-config.zoom_factor, config.zoom_factor),
                width_factor=(-config.zoom_factor, config.zoom_factor),
                fill_mode="reflect",
                seed=seed,
                name="zoom",
            ),
            tf.keras.layers.RandomContrast(
                factor=config.contrast_factor,
                value_range=config.value_range,
                seed=seed,
                name="contrast",
            ),
        ],
        name="train_augmentation",
    )


def build_mobilenetv2_model(
    config: MobileNetV2Config,
    augmentation: AugmentationConfig | None = None,
    seed: int = 42,
    weights: str | None = "imagenet",
) -> tf.keras.Model:
    """Create an ImageNet MobileNetV2 feature extractor with a 43-class softmax head.

    Public inputs are RGB float32 images in [0, 1], matching the existing GTSRB dataset
    decoder. Augmentation also operates in [0, 1]. MobileNetV2 preprocessing then scales
    to [0, 255] before calling Keras preprocess_input exactly once (result: [-1, 1]).
    """

    inputs = tf.keras.Input(
        shape=(config.image_size, config.image_size, 3), dtype=tf.float32, name="rgb_unit_input"
    )
    x = inputs
    if augmentation is not None:
        x = build_augmentation_layers(augmentation, seed=seed)(x)
    x = MobileNetV2Preprocess(name="mobilenetv2_preprocess")(x)

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(config.image_size, config.image_size, 3),
        alpha=config.alpha,
        include_top=False,
        weights=weights,
        name="mobilenetv2_backbone",
    )
    backbone.trainable = False
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = tf.keras.layers.Dropout(config.dropout_rate, name="head_dropout")(x)
    x = tf.keras.layers.Dense(config.head_units, activation="relu", name="head_dense")(x)
    x = tf.keras.layers.Dropout(config.dropout_rate, name="head_dropout_2")(x)
    outputs = tf.keras.layers.Dense(config.num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="gtsrb43_mobilenetv2_transfer")


def configure_fine_tuning(model: tf.keras.Model, last_n_layers: int) -> int:
    """Unfreeze only the final backbone layers; BatchNorm statistics remain frozen."""

    if last_n_layers <= 0:
        raise ValueError("last_n_layers must be > 0")
    backbone = model.get_layer("mobilenetv2_backbone")
    backbone.trainable = True
    cutoff = max(0, len(backbone.layers) - last_n_layers)
    trainable_count = 0
    for index, layer in enumerate(backbone.layers):
        trainable = index >= cutoff and not isinstance(layer, tf.keras.layers.BatchNormalization)
        layer.trainable = trainable
        trainable_count += int(trainable)
    return trainable_count


def preprocess_image(image_path: Path, image_config: ImageDatasetConfig) -> np.ndarray:
    """Decode, RGB-convert, bilinear resize, and scale a GTSRB image into [0, 1]."""

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = image.resize(
            (image_config.width, image_config.height), resample=Image.Resampling.BILINEAR
        )
        pixels = np.asarray(image, dtype=np.float32) / 255.0
    return pixels


def evaluate_predictions(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    """Return overall and per-class validation metrics for labels 0..42."""

    class_ids = list(range(43))
    predictions = np.argmax(probabilities, axis=1)
    report = classification_report(
        y_true, predictions, labels=class_ids, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_macro": float(precision_score(y_true, predictions, labels=class_ids, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, predictions, labels=class_ids, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, predictions, labels=class_ids, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, predictions, labels=class_ids, average="weighted", zero_division=0)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=class_ids).tolist(),
    }


def _percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else float("nan")


def evaluate_model_with_timing(
    model: tf.keras.Model,
    image_paths: Sequence[Path],
    labels: np.ndarray,
    image_config: ImageDatasetConfig,
    batch_size: int = 32,
    single_image_samples: int = 150,
) -> dict[str, Any]:
    """Evaluate validation while separating decode/resize time from model inference."""

    if len(image_paths) != len(labels) or not image_paths:
        raise ValueError("image_paths and labels must have the same nonzero length")
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    batch_warmup = preprocess_image(image_paths[0], image_config)[None, ...]
    _ = model(batch_warmup, training=False).numpy()  # exclude first-call setup from timed batches
    preprocess_total = 0.0
    inference_total = 0.0
    batch_count = 0
    prediction_batches: list[np.ndarray] = []
    observed_input_min = float("inf")
    observed_input_max = float("-inf")
    for start in range(0, len(image_paths), batch_size):
        end = min(start + batch_size, len(image_paths))
        t0 = perf_counter()
        batch_x = np.stack([preprocess_image(p, image_config) for p in image_paths[start:end]])
        preprocess_total += perf_counter() - t0
        observed_input_min = min(observed_input_min, float(batch_x.min()))
        observed_input_max = max(observed_input_max, float(batch_x.max()))
        t1 = perf_counter()
        probs = model(batch_x, training=False).numpy()
        inference_total += perf_counter() - t1
        prediction_batches.append(probs)
        batch_count += 1

    probabilities = np.concatenate(prediction_batches, axis=0)
    metrics = evaluate_predictions(labels, probabilities)
    total = preprocess_total + inference_total
    count = len(image_paths)

    sample_count = min(max(1, single_image_samples), count)
    warm_x = preprocess_image(image_paths[0], image_config)[None, ...]
    _ = model(warm_x, training=False).numpy()  # warm-up excluded from single-image statistics
    single_preprocess: list[float] = []
    single_inference: list[float] = []
    single_end_to_end: list[float] = []
    for image_path in image_paths[:sample_count]:
        t0 = perf_counter()
        sample_x = preprocess_image(image_path, image_config)[None, ...]
        pre_s = perf_counter() - t0
        t1 = perf_counter()
        _ = model(sample_x, training=False).numpy()
        infer_s = perf_counter() - t1
        single_preprocess.append(pre_s)
        single_inference.append(infer_s)
        single_end_to_end.append(pre_s + infer_s)

    return {
        "metrics": metrics,
        "probabilities_shape": list(probabilities.shape),
        "input_range": {"min": observed_input_min, "max": observed_input_max, "dtype": "float32"},
        "batch_inference": {
            "samples": count,
            "batch_size": batch_size,
            "batches": batch_count,
            "preprocessing_total_seconds": preprocess_total,
            "inference_total_seconds": inference_total,
            "end_to_end_total_seconds": total,
            "mean_inference_seconds_per_batch": inference_total / batch_count,
            "mean_end_to_end_seconds_per_batch": total / batch_count,
            "inference_seconds_per_image": inference_total / count,
            "end_to_end_seconds_per_image": total / count,
            "inference_images_per_second": count / inference_total if inference_total else float("inf"),
            "end_to_end_images_per_second": count / total if total else float("inf"),
        },
        "single_image_after_warmup": {
            "samples": sample_count,
            "preprocessing_mean_seconds": float(np.mean(single_preprocess)),
            "preprocessing_median_seconds": float(np.median(single_preprocess)),
            "preprocessing_p95_seconds": _percentile(single_preprocess, 95),
            "inference_mean_seconds": float(np.mean(single_inference)),
            "inference_median_seconds": float(np.median(single_inference)),
            "inference_p95_seconds": _percentile(single_inference, 95),
            "end_to_end_mean_seconds": float(np.mean(single_end_to_end)),
            "end_to_end_median_seconds": float(np.median(single_end_to_end)),
            "end_to_end_p95_seconds": _percentile(single_end_to_end, 95),
        },
    }


def config_as_dict(config: MobileNetV2Config, augmentation: AugmentationConfig) -> dict[str, Any]:
    result = asdict(config)
    result["augmentation"] = asdict(augmentation)
    result["input_contract"] = "RGB float32 [0,1] -> augment [0,1] -> scale to [0,255] -> preprocess_input [-1,1]"
    result["horizontal_flip"] = False
    result["augmentation_on_validation"] = False
    return result
