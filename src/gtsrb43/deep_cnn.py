"""Deep CNN utilities for GTSRB43 training/evaluation in DT10 Phase 5."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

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
from sklearn.utils.class_weight import compute_class_weight


@dataclass(frozen=True)
class ImageDatasetConfig:
    width: int = 64
    height: int = 64
    channels: int = 3
    batch_size: int = 64
    num_classes: int = 43


@dataclass(frozen=True)
class AugmentationConfig:
    rotation_factor: float = 0.06
    translation_factor: float = 0.08
    zoom_factor: float = 0.1
    contrast_factor: float = 0.1


@dataclass(frozen=True)
class DeepCnnConfig:
    conv_filters: tuple[int, int, int, int] = (32, 64, 128, 192)
    dropout_conv: float = 0.25
    dropout_head: float = 0.5
    dense_units: int = 256


def set_global_seed(seed: int) -> None:
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def ensure_class_id_range(labels: np.ndarray, min_class: int = 0, max_class: int = 42) -> None:
    if labels.size == 0:
        raise ValueError("Labels array is empty")
    min_found = int(labels.min())
    max_found = int(labels.max())
    if min_found < min_class or max_found > max_class:
        raise ValueError(
            f"Class IDs out of range. Expected within [{min_class}, {max_class}], "
            f"got [{min_found}, {max_found}]"
        )


def verify_split_separation(train_paths: Sequence[Path], val_paths: Sequence[Path]) -> None:
    train_set = {str(path) for path in train_paths}
    val_set = {str(path) for path in val_paths}
    overlap = train_set.intersection(val_set)
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(f"Train/validation overlap detected ({len(overlap)} files). Example: {sample}")


def build_augmentation_layers(config: AugmentationConfig, seed: int) -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(factor=config.rotation_factor, fill_mode="reflect", seed=seed),
            tf.keras.layers.RandomTranslation(
                height_factor=config.translation_factor,
                width_factor=config.translation_factor,
                fill_mode="reflect",
                seed=seed,
            ),
            tf.keras.layers.RandomZoom(
                height_factor=(-config.zoom_factor, 0.0),
                width_factor=(-config.zoom_factor, 0.0),
                fill_mode="reflect",
                seed=seed,
            ),
            tf.keras.layers.RandomContrast(
                factor=config.contrast_factor,
                value_range=(0.0, 1.0),
                seed=seed,
            ),
        ],
        name="train_augmentation",
    )


def _load_image_with_pillow(path_tensor: tf.Tensor, width: int, height: int, channels: int) -> np.ndarray:
    path_str = path_tensor.numpy().decode("utf-8")
    convert_mode = "RGB" if channels == 3 else "L"

    with Image.open(path_str) as image:
        image = image.convert(convert_mode)
        image = image.resize((width, height), resample=Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32)

    if channels == 1:
        array = np.expand_dims(array, axis=-1)

    array /= 255.0
    return array


def decode_and_preprocess(path: tf.Tensor, label: tf.Tensor, config: ImageDatasetConfig) -> tuple[tf.Tensor, tf.Tensor]:
    image = tf.py_function(
        func=lambda p: _load_image_with_pillow(p, config.width, config.height, config.channels),
        inp=[path],
        Tout=tf.float32,
    )
    image.set_shape((config.height, config.width, config.channels))
    return image, label


def build_tf_dataset(
    image_paths: Sequence[Path],
    labels: np.ndarray,
    config: ImageDatasetConfig,
    training: bool,
    seed: int,
) -> tf.data.Dataset:
    if len(image_paths) != len(labels):
        raise ValueError("image_paths and labels length mismatch")

    path_strings = [str(path.as_posix()) for path in image_paths]
    label_values = labels.astype(np.int32, copy=False)

    dataset = tf.data.Dataset.from_tensor_slices((path_strings, label_values))
    if training:
        # Shuffle file paths before decoding to avoid class-order skew (manifests are sorted
        # by class_id) and avoid buffering thousands of decoded float32 tensors in RAM.
        dataset = dataset.shuffle(buffer_size=len(path_strings), seed=seed, reshuffle_each_iteration=True)

    dataset = dataset.map(lambda p, y: decode_and_preprocess(p, y, config), num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(config.batch_size, drop_remainder=False)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def build_deep_cnn_model(
    image_config: ImageDatasetConfig,
    cnn_config: DeepCnnConfig,
    augmentation: tf.keras.Sequential | None = None,
) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(image_config.height, image_config.width, image_config.channels), name="input_image")

    x = inputs
    if augmentation is not None:
        x = augmentation(x)

    for idx, filters in enumerate(cnn_config.conv_filters, start=1):
        x = tf.keras.layers.Conv2D(filters, kernel_size=3, padding="same", use_bias=False, name=f"conv{idx}_a")(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn{idx}_a")(x)
        x = tf.keras.layers.ReLU(name=f"relu{idx}_a")(x)

        x = tf.keras.layers.Conv2D(filters, kernel_size=3, padding="same", use_bias=False, name=f"conv{idx}_b")(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn{idx}_b")(x)
        x = tf.keras.layers.ReLU(name=f"relu{idx}_b")(x)

        x = tf.keras.layers.MaxPooling2D(pool_size=2, name=f"pool{idx}")(x)
        x = tf.keras.layers.Dropout(cnn_config.dropout_conv, name=f"dropout{idx}")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dense(cnn_config.dense_units, use_bias=False, name="dense_head")(x)
    x = tf.keras.layers.BatchNormalization(name="dense_head_bn")(x)
    x = tf.keras.layers.ReLU(name="dense_head_relu")(x)
    x = tf.keras.layers.Dropout(cnn_config.dropout_head, name="dense_head_dropout")(x)

    outputs = tf.keras.layers.Dense(image_config.num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="gtsrb43_deep_cnn")


def compute_balanced_class_weights(labels: np.ndarray, num_classes: int) -> dict[int, float]:
    classes = np.arange(num_classes, dtype=np.int64)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    return {int(class_id): float(weight) for class_id, weight in zip(classes, weights)}


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, class_ids: Sequence[int]) -> dict:
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(class_ids),
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(class_ids),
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
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(class_ids)).tolist(),
    }
    return metrics


def model_summary_text(model: tf.keras.Model) -> str:
    lines: list[str] = []
    model.summary(print_fn=lambda line: lines.append(line))
    return "\n".join(lines) + "\n"


def preprocess_single_image(image_path: Path, image_config: ImageDatasetConfig) -> np.ndarray:
    """Load, resize, and normalize a single image into a (1, H, W, C) float32 batch in [0, 1]."""

    convert_mode = "RGB" if image_config.channels == 3 else "L"

    with Image.open(image_path) as image:
        image = image.convert(convert_mode)
        image = image.resize((image_config.width, image_config.height), resample=Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32)

    if image_config.channels == 1:
        array = np.expand_dims(array, axis=-1)

    return np.expand_dims(array / 255.0, axis=0)


def predict_single_image(model: tf.keras.Model, image_path: Path, image_config: ImageDatasetConfig) -> np.ndarray:
    batch = preprocess_single_image(image_path, image_config)
    probs = model(batch, training=False).numpy()[0]
    return probs.astype(np.float32, copy=False)


def to_serializable(value):
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def config_as_dict(image_cfg: ImageDatasetConfig, aug_cfg: AugmentationConfig, cnn_cfg: DeepCnnConfig) -> dict:
    return {
        "image": asdict(image_cfg),
        "augmentation": asdict(aug_cfg),
        "architecture": {
            "conv_filters": list(cnn_cfg.conv_filters),
            "dropout_conv": cnn_cfg.dropout_conv,
            "dropout_head": cnn_cfg.dropout_head,
            "dense_units": cnn_cfg.dense_units,
        },
    }
