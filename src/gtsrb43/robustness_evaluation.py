"""Deterministic in-memory robustness evaluation for the three GTSRB43 models (DT10 Phase 8).

This module evaluates saved Phase 4 (HOG + LinearSVC), Phase 5 (Deep CNN), and Phase 6
(MobileNetV2) checkpoints exclusively on the isolated ``robustness`` split (3,840 images)
from the approved decontaminated manifest. It never trains, fine-tunes, modifies models,
modifies raw images, or reads the official test set.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Sequence

import joblib
import numpy as np
import pandas as pd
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
from sklearn.svm import LinearSVC

from src.gtsrb43.hog_features import (
    HogConfig,
    HogFeatureExtractor,
    ImagePreprocessConfig,
    build_image_paths,
    load_split_manifest,
    select_split,
)
from src.gtsrb43.mobilenetv2 import MobileNetV2Preprocess  # noqa: F401 - registers custom Keras layer


CLASS_IDS = list(range(43))
EXPECTED_SPLIT_COUNTS = {"train": 31221, "validation": 4140, "robustness": 3840}
EXPECTED_MANIFEST_SHA256 = "d67b5745eeeab5fbd807faf59bafd033f2a456285295110da68bfd133778d761"
INPUT_SIZE = (64, 64)


@dataclass(frozen=True)
class DegradationCondition:
    """Explicit specification for one robustness evaluation condition."""

    condition_id: str
    family: str
    severity: str
    display_name: str
    params: dict[str, Any]
    seed_offset: int
    order_description: str


CONDITION_SPECS: tuple[DegradationCondition, ...] = (
    DegradationCondition(
        condition_id="clean",
        family="clean",
        severity="clean",
        display_name="Clean (Original)",
        params={},
        seed_offset=0,
        order_description="Original RGB image without modification.",
    ),
    DegradationCondition(
        condition_id="blur_mild",
        family="blur",
        severity="mild",
        display_name="Blur — Mild (k=3, σ=0.8)",
        params={"kernel_size": 3, "sigma": 0.8, "border_mode": "reflect"},
        seed_offset=100_000,
        order_description="2D separable Gaussian blur on RGB uint8 [0, 255] with reflect padding.",
    ),
    DegradationCondition(
        condition_id="blur_medium",
        family="blur",
        severity="medium",
        display_name="Blur — Medium (k=5, σ=1.5)",
        params={"kernel_size": 5, "sigma": 1.5, "border_mode": "reflect"},
        seed_offset=200_000,
        order_description="2D separable Gaussian blur on RGB uint8 [0, 255] with reflect padding.",
    ),
    DegradationCondition(
        condition_id="blur_heavy",
        family="blur",
        severity="heavy",
        display_name="Blur — Heavy (k=7, σ=2.5)",
        params={"kernel_size": 7, "sigma": 2.5, "border_mode": "reflect"},
        seed_offset=300_000,
        order_description="2D separable Gaussian blur on RGB uint8 [0, 255] with reflect padding.",
    ),
    DegradationCondition(
        condition_id="low_light_mild",
        family="low_light",
        severity="mild",
        display_name="Low Light — Mild (×0.70)",
        params={"brightness_factor": 0.70, "pixel_range": [0, 255]},
        seed_offset=400_000,
        order_description="Linear RGB pixel scaling by 0.70 in float32, rounded and clipped to uint8 [0, 255].",
    ),
    DegradationCondition(
        condition_id="low_light_medium",
        family="low_light",
        severity="medium",
        display_name="Low Light — Medium (×0.45)",
        params={"brightness_factor": 0.45, "pixel_range": [0, 255]},
        seed_offset=500_000,
        order_description="Linear RGB pixel scaling by 0.45 in float32, rounded and clipped to uint8 [0, 255].",
    ),
    DegradationCondition(
        condition_id="low_light_heavy",
        family="low_light",
        severity="heavy",
        display_name="Low Light — Heavy (×0.25)",
        params={"brightness_factor": 0.25, "pixel_range": [0, 255]},
        seed_offset=600_000,
        order_description="Linear RGB pixel scaling by 0.25 in float32, rounded and clipped to uint8 [0, 255].",
    ),
    DegradationCondition(
        condition_id="noise_mild",
        family="noise",
        severity="mild",
        display_name="Noise — Mild (σ=10)",
        params={"noise_sigma": 10.0, "pixel_range": [0, 255], "clip": [0, 255]},
        seed_offset=700_000,
        order_description="Additive zero-mean Gaussian noise N(0, 10^2) on RGB float32 [0, 255], rounded and clipped to [0, 255].",
    ),
    DegradationCondition(
        condition_id="noise_medium",
        family="noise",
        severity="medium",
        display_name="Noise — Medium (σ=25)",
        params={"noise_sigma": 25.0, "pixel_range": [0, 255], "clip": [0, 255]},
        seed_offset=800_000,
        order_description="Additive zero-mean Gaussian noise N(0, 25^2) on RGB float32 [0, 255], rounded and clipped to [0, 255].",
    ),
    DegradationCondition(
        condition_id="noise_heavy",
        family="noise",
        severity="heavy",
        display_name="Noise — Heavy (σ=45)",
        params={"noise_sigma": 45.0, "pixel_range": [0, 255], "clip": [0, 255]},
        seed_offset=900_000,
        order_description="Additive zero-mean Gaussian noise N(0, 45^2) on RGB float32 [0, 255], rounded and clipped to [0, 255].",
    ),
    DegradationCondition(
        condition_id="combo_blur_low_light",
        family="combined",
        severity="combined",
        display_name="Blur + Low Light",
        params={"kernel_size": 5, "sigma": 1.5, "border_mode": "reflect", "brightness_factor": 0.45},
        seed_offset=1_000_000,
        order_description="Step 1: Gaussian Blur (k=5, σ=1.5) -> Step 2: Low Light (brightness_factor=0.45).",
    ),
    DegradationCondition(
        condition_id="combo_low_light_noise",
        family="combined",
        severity="combined",
        display_name="Low Light + Noise",
        params={"brightness_factor": 0.45, "noise_sigma": 25.0, "pixel_range": [0, 255], "clip": [0, 255]},
        seed_offset=1_100_000,
        order_description="Step 1: Low Light (brightness_factor=0.45) -> Step 2: Gaussian Noise (σ=25.0, clipped [0, 255]).",
    ),
    DegradationCondition(
        condition_id="combo_blur_noise",
        family="combined",
        severity="combined",
        display_name="Blur + Noise",
        params={"kernel_size": 5, "sigma": 1.5, "border_mode": "reflect", "noise_sigma": 25.0, "pixel_range": [0, 255], "clip": [0, 255]},
        seed_offset=1_200_000,
        order_description="Step 1: Gaussian Blur (k=5, σ=1.5) -> Step 2: Gaussian Noise (σ=25.0, clipped [0, 255]).",
    ),
)

CONDITION_BY_ID: dict[str, DegradationCondition] = {spec.condition_id: spec for spec in CONDITION_SPECS}


@dataclass(frozen=True)
class HogSvmEvalRuntime:
    model: LinearSVC
    extractor: HogFeatureExtractor
    class_ids: tuple[int, ...]
    checkpoint_path: Path
    checkpoint_sha256: str


@dataclass(frozen=True)
class KerasEvalRuntime:
    model_id: str
    model: tf.keras.Model
    checkpoint_path: Path
    checkpoint_sha256: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_robustness_manifest(manifest_path: Path, project_root: Path) -> tuple[pd.DataFrame, list[Path], np.ndarray, dict[str, Any]]:
    """Verify the approved decontaminated manifest and isolate the 3,840-image robustness split."""

    resolved = manifest_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Manifest not found: {resolved}")

    digest = sha256_file(resolved)
    if digest != EXPECTED_MANIFEST_SHA256:
        raise ValueError(
            f"Manifest SHA-256 mismatch: expected {EXPECTED_MANIFEST_SHA256}, got {digest}"
        )

    frame = load_split_manifest(resolved)
    split_counts = {str(k): int(v) for k, v in frame.groupby("split").size().to_dict().items()}
    if split_counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Split count mismatch: expected {EXPECTED_SPLIT_COUNTS}, got {split_counts}")

    sources = sorted(str(v) for v in frame["source"].dropna().unique())
    if sources != ["train"]:
        raise ValueError(f"Manifest must contain only source='train' (no official test); got {sources}")

    all_classes = sorted(int(v) for v in frame["class_id"].unique())
    if all_classes != CLASS_IDS:
        raise ValueError(f"Manifest class IDs must cover 0..42; got {len(all_classes)} classes")

    if frame["track_id"].isna().any() or (frame["track_id"].astype(str).str.strip() == "").any():
        raise ValueError("Manifest contains missing track_id values")

    track_split_counts = frame.groupby(["class_id", "track_id"])["split"].nunique()
    track_leaks = int((track_split_counts > 1).sum())
    hash_split_counts = frame[frame["sha256"].astype(str).str.len() > 0].groupby("sha256")["split"].nunique()
    hash_leaks = int((hash_split_counts > 1).sum())
    if track_leaks > 0 or hash_leaks > 0:
        raise ValueError(f"Data leakage detected in manifest: track_leaks={track_leaks}, hash_leaks={hash_leaks}")

    rob_df = select_split(frame, "robustness")
    train_val_df = frame[frame["split"].isin(["train", "validation"])]

    rob_classes = sorted(int(v) for v in rob_df["class_id"].unique())
    if rob_classes != CLASS_IDS:
        raise ValueError(f"Robustness split must contain all 43 classes 0..42; got {len(rob_classes)}")

    rob_hashes = set(rob_df["sha256"].astype(str))
    tv_hashes = set(train_val_df["sha256"].astype(str))
    rob_hash_overlap = len(rob_hashes.intersection(tv_hashes))

    rob_tracks = set(zip(rob_df["class_id"].astype(int), rob_df["track_id"].astype(str)))
    tv_tracks = set(zip(train_val_df["class_id"].astype(int), train_val_df["track_id"].astype(str)))
    rob_track_overlap = len(rob_tracks.intersection(tv_tracks))

    if rob_hash_overlap > 0 or rob_track_overlap > 0:
        raise ValueError(
            f"Robustness leakage vs train/validation: hash_overlap={rob_hash_overlap}, track_overlap={rob_track_overlap}"
        )

    rob_paths = build_image_paths(rob_df, project_root)
    rob_labels = rob_df["class_id"].to_numpy(dtype=np.int64)
    per_class_counts = {int(k): int(v) for k, v in rob_df["class_id"].value_counts().sort_index().items()}

    audit = {
        "manifest_path": resolved.as_posix(),
        "manifest_sha256": digest,
        "split_counts": split_counts,
        "sources": sources,
        "robustness_samples": int(len(rob_df)),
        "robustness_classes_count": int(len(rob_classes)),
        "robustness_class_id_min": int(rob_labels.min()),
        "robustness_class_id_max": int(rob_labels.max()),
        "robustness_tracks": int(len(rob_tracks)),
        "track_leakage_total": track_leaks,
        "cross_split_hash_overlap_total": hash_leaks,
        "robustness_vs_train_val_hash_overlap": int(rob_hash_overlap),
        "robustness_vs_train_val_track_overlap": int(rob_track_overlap),
        "missing_robustness_files": 0,
        "official_test_used": False,
        "robustness_class_counts": per_class_counts,
    }
    return rob_df, rob_paths, rob_labels, audit


def _gaussian_kernel_1d(kernel_size: int, sigma: float) -> np.ndarray:
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer; got {kernel_size}")
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0; got {sigma}")
    radius = kernel_size // 2
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / float(sigma)) ** 2)
    kernel /= kernel.sum()
    return kernel.astype(np.float32)


def apply_gaussian_blur(image: Image.Image, kernel_size: int, sigma: float) -> Image.Image:
    """Apply explicit discrete separable 2D Gaussian blur (reflect border) in memory."""

    kernel = _gaussian_kernel_1d(kernel_size, sigma)
    radius = kernel_size // 2
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)

    # Horizontal pass
    pad_x = np.pad(arr, ((0, 0), (radius, radius), (0, 0)), mode="reflect")
    horiz = np.zeros_like(arr, dtype=np.float32)
    for idx, weight in enumerate(kernel):
        horiz += float(weight) * pad_x[:, idx : idx + arr.shape[1], :]

    # Vertical pass
    pad_y = np.pad(horiz, ((radius, radius), (0, 0), (0, 0)), mode="reflect")
    blurred = np.zeros_like(arr, dtype=np.float32)
    for idx, weight in enumerate(kernel):
        blurred += float(weight) * pad_y[idx : idx + arr.shape[0], :, :]

    out = np.clip(np.rint(blurred), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def apply_low_light(image: Image.Image, brightness_factor: float) -> Image.Image:
    """Reduce brightness linearly in RGB [0, 255] with rounding and clipping."""

    factor = float(brightness_factor)
    if not 0.0 <= factor <= 1.0:
        raise ValueError(f"brightness_factor must be in [0, 1]; got {factor}")
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    darkened = np.clip(np.rint(arr * factor), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(darkened, mode="RGB")


def apply_gaussian_noise(image: Image.Image, sigma: float, seed: int) -> Image.Image:
    """Add deterministic zero-mean Gaussian noise N(0, sigma^2) in RGB [0, 255] with clipping."""

    noise_sigma = float(sigma)
    if noise_sigma < 0.0:
        raise ValueError(f"sigma must be >= 0; got {noise_sigma}")
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    if noise_sigma == 0.0:
        return Image.fromarray(arr.astype(np.uint8), mode="RGB")
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(loc=0.0, scale=noise_sigma, size=arr.shape).astype(np.float32)
    noisy = np.clip(np.rint(arr + noise), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(noisy, mode="RGB")


def apply_condition(
    original: Image.Image,
    condition: DegradationCondition,
    sample_index: int,
    base_seed: int = 42,
) -> Image.Image:
    """Create a brand-new RGB degraded image in memory without mutating ``original``."""

    rgb = original.convert("RGB").copy()
    cid = condition.condition_id
    params = condition.params
    sample_seed = int(base_seed) + int(condition.seed_offset) + int(sample_index)

    if cid == "clean":
        return rgb
    if condition.family == "blur":
        return apply_gaussian_blur(rgb, int(params["kernel_size"]), float(params["sigma"]))
    if condition.family == "low_light":
        return apply_low_light(rgb, float(params["brightness_factor"]))
    if condition.family == "noise":
        return apply_gaussian_noise(rgb, float(params["noise_sigma"]), seed=sample_seed)
    if cid == "combo_blur_low_light":
        step1 = apply_gaussian_blur(rgb, int(params["kernel_size"]), float(params["sigma"]))
        return apply_low_light(step1, float(params["brightness_factor"]))
    if cid == "combo_low_light_noise":
        step1 = apply_low_light(rgb, float(params["brightness_factor"]))
        return apply_gaussian_noise(step1, float(params["noise_sigma"]), seed=sample_seed)
    if cid == "combo_blur_noise":
        step1 = apply_gaussian_blur(rgb, int(params["kernel_size"]), float(params["sigma"]))
        return apply_gaussian_noise(step1, float(params["noise_sigma"]), seed=sample_seed)
    raise ValueError(f"Unsupported robustness condition_id: {cid}")


def load_hog_svm_runtime(project_root: Path) -> HogSvmEvalRuntime:
    bundle_path = (project_root / "models" / "gtsrb43" / "hog_svm" / "hog_svm_bundle.joblib").resolve()
    if not bundle_path.is_file():
        raise FileNotFoundError(f"HOG-SVM bundle not found: {bundle_path}")
    bundle = joblib.load(bundle_path)
    model = bundle.get("model")
    if not isinstance(model, LinearSVC):
        raise TypeError("HOG-SVM bundle does not contain a LinearSVC model")
    class_ids = tuple(int(c) for c in bundle["class_ids"])
    if list(class_ids) != CLASS_IDS or [int(c) for c in model.classes_] != CLASS_IDS:
        raise ValueError("HOG-SVM class_ids do not match GTSRB43 0..42")

    prep_cfg = dict(bundle["preprocess_config"])
    hog_cfg = dict(bundle["hog_config"])
    for key in ("pixels_per_cell", "cells_per_block"):
        if key in hog_cfg:
            hog_cfg[key] = tuple(int(v) for v in hog_cfg[key])
    extractor = HogFeatureExtractor(ImagePreprocessConfig(**prep_cfg), HogConfig(**hog_cfg))
    return HogSvmEvalRuntime(
        model=model,
        extractor=extractor,
        class_ids=class_ids,
        checkpoint_path=bundle_path,
        checkpoint_sha256=sha256_file(bundle_path),
    )


def load_keras_runtime(project_root: Path, model_id: str) -> KerasEvalRuntime:
    if model_id == "deep_cnn":
        ckpt = (project_root / "models" / "gtsrb43" / "deep_cnn" / "deep_cnn_best.keras").resolve()
    elif model_id == "mobilenetv2":
        ckpt = (project_root / "models" / "gtsrb43" / "mobilenetv2" / "mobilenetv2_best.keras").resolve()
    else:
        raise ValueError(f"Unsupported Keras model_id: {model_id}")

    if not ckpt.is_file():
        raise FileNotFoundError(f"{model_id} checkpoint not found: {ckpt}")

    model = tf.keras.models.load_model(ckpt, compile=False, safe_mode=True)
    if tuple(model.input_shape[1:]) != (64, 64, 3):
        raise ValueError(f"{model_id} expected input shape (None, 64, 64, 3); got {model.input_shape}")
    if tuple(model.output_shape) != (None, 43):
        raise ValueError(f"{model_id} expected output shape (None, 43); got {model.output_shape}")
    if model_id == "mobilenetv2" and "mobilenetv2_preprocess" not in {layer.name for layer in model.layers}:
        raise ValueError("MobileNetV2 checkpoint missing embedded 'mobilenetv2_preprocess' layer")

    return KerasEvalRuntime(
        model_id=model_id,
        model=model,
        checkpoint_path=ckpt,
        checkpoint_sha256=sha256_file(ckpt),
    )


def preprocess_image_for_hog(image: Image.Image, runtime: HogSvmEvalRuntime) -> np.ndarray:
    cfg = runtime.extractor.preprocess_config
    gray = image.convert(cfg.convert_mode)
    resized = gray.resize((cfg.width, cfg.height), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("HOG preprocessing expected a 2D grayscale array")
    return runtime.extractor.extract_hog(arr)


def preprocess_image_for_keras_unit_rgb(image: Image.Image) -> np.ndarray:
    resized = image.convert("RGB").resize(INPUT_SIZE, resample=Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    if float(arr.min()) < 0.0 or float(arr.max()) > 1.0:
        raise ValueError("RGB unit preprocessing produced values outside [0, 1]")
    return arr


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute required 43-class metrics, confusion matrix, and per-class recall/F1."""

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    if y_true_arr.shape != y_pred_arr.shape or y_true_arr.size == 0:
        raise ValueError("y_true and y_pred must have identical non-empty shapes")
    if int(y_pred_arr.min()) < 0 or int(y_pred_arr.max()) > 42:
        raise ValueError(f"Predicted class IDs out of [0, 42]: [{y_pred_arr.min()}, {y_pred_arr.max()}]")

    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=CLASS_IDS,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=CLASS_IDS)
    total = int(y_true_arr.size)
    correct = int(np.sum(y_true_arr == y_pred_arr))
    errors = total - correct

    per_class: dict[int, dict[str, float | int]] = {}
    for cid in CLASS_IDS:
        row = report[str(cid)]
        per_class[cid] = {
            "precision": float(row["precision"]),
            "recall": float(row["recall"]),
            "f1_score": float(row["f1-score"]),
            "support": int(row["support"]),
        }

    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision_macro": float(precision_score(y_true_arr, y_pred_arr, labels=CLASS_IDS, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true_arr, y_pred_arr, labels=CLASS_IDS, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true_arr, y_pred_arr, labels=CLASS_IDS, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true_arr, y_pred_arr, labels=CLASS_IDS, average="weighted", zero_division=0)),
        "correct_count": correct,
        "error_count": errors,
        "total_count": total,
        "per_class": per_class,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }


def compute_degradation_deltas(clean_metrics: dict[str, Any], cond_metrics: dict[str, Any]) -> dict[str, Any]:
    """Compute absolute and relative drops vs Clean, plus most/least affected classes."""

    clean_acc = float(clean_metrics["accuracy"])
    clean_f1 = float(clean_metrics["f1_macro"])
    cond_acc = float(cond_metrics["accuracy"])
    cond_f1 = float(cond_metrics["f1_macro"])

    acc_drop = clean_acc - cond_acc
    f1_drop = clean_f1 - cond_f1
    acc_rel_drop_pct = (acc_drop / clean_acc * 100.0) if clean_acc > 0 else float("nan")
    f1_rel_drop_pct = (f1_drop / clean_f1 * 100.0) if clean_f1 > 0 else float("nan")

    class_changes: list[dict[str, Any]] = []
    for cid in CLASS_IDS:
        c_clean = clean_metrics["per_class"][cid]
        c_cond = cond_metrics["per_class"][cid]
        class_changes.append(
            {
                "class_id": cid,
                "support": int(c_cond["support"]),
                "clean_recall": float(c_clean["recall"]),
                "cond_recall": float(c_cond["recall"]),
                "recall_drop": float(c_clean["recall"] - c_cond["recall"]),
                "clean_f1": float(c_clean["f1_score"]),
                "cond_f1": float(c_cond["f1_score"]),
                "f1_drop": float(c_clean["f1_score"] - c_cond["f1_score"]),
            }
        )

    most_affected = sorted(class_changes, key=lambda r: (-r["f1_drop"], r["cond_f1"], r["class_id"]))[:5]
    best_preserved = sorted(class_changes, key=lambda r: (-r["cond_f1"], r["f1_drop"], -r["support"], r["class_id"]))[:5]

    return {
        "accuracy_drop_vs_clean": float(acc_drop),
        "f1_macro_drop_vs_clean": float(f1_drop),
        "accuracy_relative_drop_pct": float(acc_rel_drop_pct),
        "f1_macro_relative_drop_pct": float(f1_rel_drop_pct),
        "most_affected_classes": most_affected,
        "best_preserved_classes": best_preserved,
    }


def _percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else float("nan")


def evaluate_hog_svm_condition(
    runtime: HogSvmEvalRuntime,
    image_paths: Sequence[Path],
    labels: np.ndarray,
    condition: DegradationCondition,
    batch_size: int = 128,
    base_seed: int = 42,
) -> dict[str, Any]:
    """Evaluate HOG + LinearSVC on one robustness condition with separated timing."""

    total = len(image_paths)
    # Warm up extractor + SVM outside timed loop
    with Image.open(image_paths[0]) as warm_img:
        warm_feat = preprocess_image_for_hog(warm_img.convert("RGB"), runtime)[None, :]
    _ = runtime.model.decision_function(warm_feat)

    io_and_degrade_s = 0.0
    preprocess_s = 0.0
    inference_s = 0.0
    preds_all: list[np.ndarray] = []

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        t_deg0 = perf_counter()
        degraded_batch: list[Image.Image] = []
        for offset, path in enumerate(image_paths[start:end]):
            with Image.open(path) as src:
                degraded_batch.append(apply_condition(src, condition, sample_index=start + offset, base_seed=base_seed))
        io_and_degrade_s += perf_counter() - t_deg0

        t_pre0 = perf_counter()
        feat_batch = np.stack([preprocess_image_for_hog(img, runtime) for img in degraded_batch]).astype(np.float32, copy=False)
        preprocess_s += perf_counter() - t_pre0

        t_inf0 = perf_counter()
        scores = np.asarray(runtime.model.decision_function(feat_batch), dtype=np.float64)
        if scores.ndim == 1:
            scores = scores[None, :]
        batch_indices = np.argmax(scores, axis=1)
        batch_preds = np.asarray([runtime.class_ids[int(i)] for i in batch_indices], dtype=np.int64)
        inference_s += perf_counter() - t_inf0
        preds_all.append(batch_preds)

    y_pred = np.concatenate(preds_all, axis=0)
    metrics = compute_classification_metrics(labels, y_pred)
    e2e_s = preprocess_s + inference_s

    return {
        "model_id": "hog_svm",
        "score_type": "decision_score",
        "condition": asdict(condition),
        "metrics": metrics,
        "batch_latency": {
            "samples": total,
            "batch_size": int(batch_size),
            "batches": int(math.ceil(total / batch_size)),
            "io_and_degradation_seconds": float(io_and_degrade_s),
            "preprocessing_total_seconds": float(preprocess_s),
            "inference_total_seconds": float(inference_s),
            "end_to_end_total_seconds": float(e2e_s),
            "preprocessing_seconds_per_image": float(preprocess_s / total),
            "inference_seconds_per_image": float(inference_s / total),
            "end_to_end_seconds_per_image": float(e2e_s / total),
            "inference_images_per_second": float(total / inference_s) if inference_s > 0 else float("inf"),
            "end_to_end_images_per_second": float(total / e2e_s) if e2e_s > 0 else float("inf"),
        },
    }


def evaluate_keras_condition(
    runtime: KerasEvalRuntime,
    image_paths: Sequence[Path],
    labels: np.ndarray,
    condition: DegradationCondition,
    batch_size: int = 64,
    base_seed: int = 42,
) -> dict[str, Any]:
    """Evaluate Deep CNN or MobileNetV2 on one robustness condition (training=False, no aug)."""

    total = len(image_paths)
    with Image.open(image_paths[0]) as warm_img:
        warm_x = preprocess_image_for_keras_unit_rgb(warm_img)[None, ...]
    warm_probs = runtime.model(warm_x, training=False).numpy()
    if warm_probs.shape != (1, 43):
        raise ValueError(f"{runtime.model_id} unexpected output shape {warm_probs.shape}")

    io_and_degrade_s = 0.0
    preprocess_s = 0.0
    inference_s = 0.0
    max_softmax_err = 0.0
    input_min = float("inf")
    input_max = float("-inf")
    preds_all: list[np.ndarray] = []

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        t_deg0 = perf_counter()
        degraded_batch: list[Image.Image] = []
        for offset, path in enumerate(image_paths[start:end]):
            with Image.open(path) as src:
                degraded_batch.append(apply_condition(src, condition, sample_index=start + offset, base_seed=base_seed))
        io_and_degrade_s += perf_counter() - t_deg0

        t_pre0 = perf_counter()
        batch_x = np.stack([preprocess_image_for_keras_unit_rgb(img) for img in degraded_batch]).astype(np.float32, copy=False)
        preprocess_s += perf_counter() - t_pre0
        input_min = min(input_min, float(batch_x.min()))
        input_max = max(input_max, float(batch_x.max()))

        t_inf0 = perf_counter()
        probs = runtime.model(batch_x, training=False).numpy()
        inference_s += perf_counter() - t_inf0

        row_err = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
        max_softmax_err = max(max_softmax_err, row_err)
        if row_err > 1e-3:
            raise ValueError(f"{runtime.model_id} softmax row sum error too large: {row_err}")
        preds_all.append(np.argmax(probs, axis=1).astype(np.int64))

    y_pred = np.concatenate(preds_all, axis=0)
    metrics = compute_classification_metrics(labels, y_pred)
    e2e_s = preprocess_s + inference_s

    return {
        "model_id": runtime.model_id,
        "score_type": "softmax_probability",
        "condition": asdict(condition),
        "input_range": {"min": float(input_min), "max": float(input_max), "dtype": "float32"},
        "max_softmax_row_sum_error": float(max_softmax_err),
        "metrics": metrics,
        "batch_latency": {
            "samples": total,
            "batch_size": int(batch_size),
            "batches": int(math.ceil(total / batch_size)),
            "io_and_degradation_seconds": float(io_and_degrade_s),
            "preprocessing_total_seconds": float(preprocess_s),
            "inference_total_seconds": float(inference_s),
            "end_to_end_total_seconds": float(e2e_s),
            "preprocessing_seconds_per_image": float(preprocess_s / total),
            "inference_seconds_per_image": float(inference_s / total),
            "end_to_end_seconds_per_image": float(e2e_s / total),
            "inference_images_per_second": float(total / inference_s) if inference_s > 0 else float("inf"),
            "end_to_end_images_per_second": float(total / e2e_s) if e2e_s > 0 else float("inf"),
        },
    }


def measure_single_image_latency(
    model_id: str,
    runtime: HogSvmEvalRuntime | KerasEvalRuntime,
    image_paths: Sequence[Path],
    sample_size: int = 150,
    warmup_runs: int = 5,
) -> dict[str, Any]:
    """Measure warm single-image (batch=1) preprocessing, inference, and end-to-end latency on CPU."""

    if sample_size <= 0 or not image_paths:
        raise ValueError("sample_size must be > 0 and image_paths must be non-empty")

    chosen_paths = list(image_paths[: min(sample_size, len(image_paths))])

    def _run_one(path: Path) -> tuple[float, float]:
        if isinstance(runtime, HogSvmEvalRuntime):
            t0 = perf_counter()
            with Image.open(path) as img:
                feat = preprocess_image_for_hog(img.convert("RGB"), runtime)[None, :]
            t1 = perf_counter()
            _ = runtime.model.decision_function(feat)
            t2 = perf_counter()
            return t1 - t0, t2 - t1

        t0 = perf_counter()
        with Image.open(path) as img:
            batch_x = preprocess_image_for_keras_unit_rgb(img)[None, ...]
        t1 = perf_counter()
        _ = runtime.model(batch_x, training=False).numpy()
        t2 = perf_counter()
        return t1 - t0, t2 - t1

    for i in range(min(warmup_runs, len(chosen_paths))):
        _run_one(chosen_paths[i])

    pre_list: list[float] = []
    inf_list: list[float] = []
    e2e_list: list[float] = []
    for path in chosen_paths:
        pre_s, inf_s = _run_one(path)
        pre_list.append(pre_s)
        inf_list.append(inf_s)
        e2e_list.append(pre_s + inf_s)

    e2e_total = float(np.sum(e2e_list))
    inf_total = float(np.sum(inf_list))
    n = len(chosen_paths)

    return {
        "model_id": model_id,
        "samples": n,
        "warmup_runs": min(warmup_runs, n),
        "preprocessing_mean_seconds": float(np.mean(pre_list)),
        "preprocessing_median_seconds": float(np.median(pre_list)),
        "preprocessing_p95_seconds": _percentile(pre_list, 95),
        "inference_mean_seconds": float(np.mean(inf_list)),
        "inference_median_seconds": float(np.median(inf_list)),
        "inference_p95_seconds": _percentile(inf_list, 95),
        "end_to_end_mean_seconds": float(np.mean(e2e_list)),
        "end_to_end_median_seconds": float(np.median(e2e_list)),
        "end_to_end_p95_seconds": _percentile(e2e_list, 95),
        "inference_images_per_second": float(n / inf_total) if inf_total > 0 else float("inf"),
        "end_to_end_images_per_second": float(n / e2e_total) if e2e_total > 0 else float("inf"),
    }


def to_serializable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
