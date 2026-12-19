"""Final locked Official Test evaluation utilities for DT10 Phase 10 (GTSRB43).

Evaluates the frozen Phase 4 (HOG + LinearSVC), Phase 5 (Deep CNN), and Phase 6
(MobileNetV2) checkpoints once on the 12,630-image GTSRB Official Final Test set
without any training, fine-tuning, hyperparameter selection, or data modification.
"""

from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.gtsrb43.robustness_evaluation import (
    CLASS_IDS,
    EXPECTED_MANIFEST_SHA256,
    HogSvmEvalRuntime,
    KerasEvalRuntime,
    load_hog_svm_runtime,
    load_keras_runtime,
    measure_single_image_latency,
    preprocess_image_for_hog,
    preprocess_image_for_keras_unit_rgb,
    sha256_file,
)


EXPECTED_OFFICIAL_TEST_COUNT = 12630


def verify_official_test_dataset(project_root: Path) -> tuple[pd.DataFrame, list[Path], np.ndarray, dict[str, Any]]:
    """Verify Official Test integrity (12,630 images, 43 classes, zero overlap with dev splits)."""

    root = project_root.resolve()
    gt_path = root / "data" / "raw" / "gtsrb" / "GT-final_test.csv"
    inv_path = root / "data" / "manifests" / "gtsrb_test_inventory.csv"
    dev_manifest_path = root / "data" / "processed" / "gtsrb43_track_split_seed42_decontaminated.csv"
    test_images_dir = root / "data" / "raw" / "gtsrb" / "GTSRB_Final_Test_Images"

    for req in (gt_path, inv_path, dev_manifest_path):
        if not req.is_file():
            raise FileNotFoundError(f"Required Official Test verification file missing: {req}")
    if not test_images_dir.is_dir():
        raise FileNotFoundError(f"Official Test images directory missing: {test_images_dir}")

    dev_sha = sha256_file(dev_manifest_path)
    if dev_sha != EXPECTED_MANIFEST_SHA256:
        raise ValueError(f"Decontaminated manifest SHA-256 mismatch: expected {EXPECTED_MANIFEST_SHA256}, got {dev_sha}")

    gt_df = pd.read_csv(gt_path, sep=";")
    inv_df = pd.read_csv(inv_path)
    dev_df = pd.read_csv(dev_manifest_path)

    if len(gt_df) != EXPECTED_OFFICIAL_TEST_COUNT:
        raise ValueError(f"Official Test GT row count mismatch: expected {EXPECTED_OFFICIAL_TEST_COUNT}, got {len(gt_df)}")
    if len(inv_df) != EXPECTED_OFFICIAL_TEST_COUNT:
        raise ValueError(f"Official Test inventory row count mismatch: expected {EXPECTED_OFFICIAL_TEST_COUNT}, got {len(inv_df)}")

    gt_filenames = gt_df["Filename"].astype(str).tolist()
    inv_filenames = inv_df["filename"].astype(str).tolist()
    if gt_filenames != inv_filenames:
        raise ValueError("GT-final_test.csv Filename order/values do not match gtsrb_test_inventory.csv")

    gt_classes = gt_df["ClassId"].astype(int).tolist()
    inv_classes = inv_df["class_id"].astype(int).tolist()
    if gt_classes != inv_classes:
        raise ValueError("GT-final_test.csv ClassId values do not match gtsrb_test_inventory.csv")

    unique_classes = sorted(set(gt_classes))
    if unique_classes != CLASS_IDS:
        raise ValueError(f"Official Test classes do not match 0..42: got {len(unique_classes)} unique classes")

    test_hashes = set(inv_df["sha256"].astype(str))
    dev_hashes = set(dev_df["sha256"].astype(str))
    hash_overlap = len(test_hashes.intersection(dev_hashes))
    if hash_overlap != 0:
        raise ValueError(f"SHA-256 overlap detected between Official Test and decontaminated dev manifest: {hash_overlap}")

    test_rel_paths = set(inv_df["relative_path"].astype(str))
    dev_rel_paths = set(dev_df["relative_path"].astype(str))
    path_overlap = len(test_rel_paths.intersection(dev_rel_paths))
    if path_overlap != 0:
        raise ValueError(f"Path overlap detected between Official Test and dev manifest: {path_overlap}")

    paths: list[Path] = []
    missing: list[str] = []
    for filename in gt_filenames:
        img_path = test_images_dir / filename
        if not img_path.is_file():
            missing.append(filename)
        paths.append(img_path)
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} Official Test image files; first: {missing[0]}")

    labels = np.asarray(gt_classes, dtype=np.int64)
    per_class_counts = {int(k): int(v) for k, v in pd.Series(labels).value_counts().sort_index().items()}

    audit = {
        "gt_path": gt_path.as_posix(),
        "gt_sha256": sha256_file(gt_path),
        "inventory_path": inv_path.as_posix(),
        "inventory_sha256": sha256_file(inv_path),
        "dev_manifest_path": dev_manifest_path.as_posix(),
        "dev_manifest_sha256": dev_sha,
        "official_test_images_count": int(len(paths)),
        "official_test_classes_count": int(len(unique_classes)),
        "class_id_min": int(labels.min()),
        "class_id_max": int(labels.max()),
        "gt_matches_inventory_exact": True,
        "missing_files": 0,
        "sha256_overlap_with_decontaminated_dev": int(hash_overlap),
        "path_overlap_with_decontaminated_dev": int(path_overlap),
        "roi_crop_used": False,
        "augmentation_used": False,
        "horizontal_flip_used": False,
        "class_support_min": int(min(per_class_counts.values())),
        "class_support_max": int(max(per_class_counts.values())),
        "class_counts": per_class_counts,
    }
    return gt_df, paths, labels, audit


def compute_official_test_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute full Phase 10 Official Test metrics (macro & weighted precision/recall/F1, 43x43 CM)."""

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    if y_true_arr.shape != y_pred_arr.shape or y_true_arr.size == 0:
        raise ValueError("y_true and y_pred must have matching non-empty shapes")
    if int(y_pred_arr.min()) < 0 or int(y_pred_arr.max()) > 42:
        raise ValueError(f"Predicted class IDs out of [0, 42]: [{y_pred_arr.min()}, {y_pred_arr.max()}]")

    report = classification_report(
        y_true_arr, y_pred_arr, labels=CLASS_IDS, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=CLASS_IDS)
    total = int(y_true_arr.size)
    correct = int(np.sum(y_true_arr == y_pred_arr))
    errors = total - correct

    per_class: dict[int, dict[str, float | int]] = {}
    per_class_list: list[dict[str, float | int]] = []
    for cid in CLASS_IDS:
        row = report[str(cid)]
        rec = {
            "class_id": cid,
            "precision": float(row["precision"]),
            "recall": float(row["recall"]),
            "f1_score": float(row["f1-score"]),
            "support": int(row["support"]),
        }
        per_class[cid] = {k: v for k, v in rec.items() if k != "class_id"}
        per_class_list.append(rec)

    pairs: list[dict[str, int]] = []
    for t in CLASS_IDS:
        for p in CLASS_IDS:
            if t != p and int(cm[t, p]) > 0:
                pairs.append({"true_class_id": t, "pred_class_id": p, "count": int(cm[t, p])})
    pairs.sort(key=lambda r: (-r["count"], r["true_class_id"], r["pred_class_id"]))

    weakest = sorted(per_class_list, key=lambda r: (r["f1_score"], r["recall"], r["class_id"]))[:5]
    strongest = sorted(per_class_list, key=lambda r: (-r["f1_score"], -r["support"], r["class_id"]))[:5]
    perfect_classes = [int(r["class_id"]) for r in per_class_list if math.isclose(float(r["f1_score"]), 1.0, abs_tol=1e-12)]

    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision_macro": float(precision_score(y_true_arr, y_pred_arr, labels=CLASS_IDS, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true_arr, y_pred_arr, labels=CLASS_IDS, average="weighted", zero_division=0)),
        "recall_macro": float(recall_score(y_true_arr, y_pred_arr, labels=CLASS_IDS, average="macro", zero_division=0)),
        "recall_weighted": float(recall_score(y_true_arr, y_pred_arr, labels=CLASS_IDS, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true_arr, y_pred_arr, labels=CLASS_IDS, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true_arr, y_pred_arr, labels=CLASS_IDS, average="weighted", zero_division=0)),
        "correct_count": correct,
        "error_count": errors,
        "total_count": total,
        "perfect_f1_class_count": len(perfect_classes),
        "perfect_f1_classes": perfect_classes,
        "weakest_classes": weakest,
        "strongest_classes": strongest,
        "top_confusion_pairs": pairs[:15],
        "per_class": per_class,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_model_on_official_test(
    project_root: Path,
    model_id: str,
    test_paths: Sequence[Path],
    test_labels: np.ndarray,
    batch_size: int,
    single_latency_samples: int = 150,
    warmup_runs: int = 5,
) -> dict[str, Any]:
    """Load one frozen model (timed separately), evaluate all 12,630 Official Test images, and time latency."""

    t_load0 = perf_counter()
    if model_id == "hog_svm":
        runtime: HogSvmEvalRuntime | KerasEvalRuntime = load_hog_svm_runtime(project_root)
        score_type = "decision_score"
    elif model_id in {"deep_cnn", "mobilenetv2"}:
        runtime = load_keras_runtime(project_root, model_id)
        score_type = "softmax_probability"
    else:
        raise ValueError(f"Unsupported model_id: {model_id}")
    model_load_seconds = perf_counter() - t_load0

    total = len(test_paths)
    # Warm up batch path outside timed loop
    with Image.open(test_paths[0]) as warm_img:
        if isinstance(runtime, HogSvmEvalRuntime):
            warm_x = preprocess_image_for_hog(warm_img.convert("RGB"), runtime)[None, :]
            _ = runtime.model.decision_function(warm_x)
        else:
            warm_x = preprocess_image_for_keras_unit_rgb(warm_img)[None, ...]
            warm_p = runtime.model(warm_x, training=False).numpy()
            if warm_p.shape != (1, 43):
                raise ValueError(f"{model_id} unexpected output shape: {warm_p.shape}")

    preprocess_s = 0.0
    inference_s = 0.0
    max_softmax_err: float | None = 0.0 if not isinstance(runtime, HogSvmEvalRuntime) else None
    input_min: float | None = float("inf") if not isinstance(runtime, HogSvmEvalRuntime) else None
    input_max: float | None = float("-inf") if not isinstance(runtime, HogSvmEvalRuntime) else None
    preds_all: list[np.ndarray] = []

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        chunk_paths = test_paths[start:end]

        if isinstance(runtime, HogSvmEvalRuntime):
            t_pre0 = perf_counter()
            feats = []
            for p in chunk_paths:
                with Image.open(p) as img:
                    feats.append(preprocess_image_for_hog(img.convert("RGB"), runtime))
            feat_batch = np.stack(feats).astype(np.float32, copy=False)
            preprocess_s += perf_counter() - t_pre0

            t_inf0 = perf_counter()
            scores = np.asarray(runtime.model.decision_function(feat_batch), dtype=np.float64)
            if scores.ndim == 1:
                scores = scores[None, :]
            batch_idx = np.argmax(scores, axis=1)
            batch_preds = np.asarray([runtime.class_ids[int(i)] for i in batch_idx], dtype=np.int64)
            inference_s += perf_counter() - t_inf0
            preds_all.append(batch_preds)
        else:
            t_pre0 = perf_counter()
            imgs = []
            for p in chunk_paths:
                with Image.open(p) as img:
                    imgs.append(preprocess_image_for_keras_unit_rgb(img))
            batch_x = np.stack(imgs).astype(np.float32, copy=False)
            preprocess_s += perf_counter() - t_pre0

            assert input_min is not None and input_max is not None and max_softmax_err is not None
            input_min = min(input_min, float(batch_x.min()))
            input_max = max(input_max, float(batch_x.max()))

            t_inf0 = perf_counter()
            probs = runtime.model(batch_x, training=False).numpy()
            inference_s += perf_counter() - t_inf0

            row_err = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
            max_softmax_err = max(max_softmax_err, row_err)
            if row_err > 1e-3:
                raise ValueError(f"{model_id} softmax row sum error exceeded tolerance: {row_err}")
            preds_all.append(np.argmax(probs, axis=1).astype(np.int64))

    y_pred = np.concatenate(preds_all, axis=0)
    metrics = compute_official_test_metrics(test_labels, y_pred)
    e2e_s = preprocess_s + inference_s

    single_latency = measure_single_image_latency(
        model_id=model_id,
        runtime=runtime,
        image_paths=test_paths,
        sample_size=single_latency_samples,
        warmup_runs=warmup_runs,
    )

    batch_latency = {
        "samples": int(total),
        "batch_size": int(batch_size),
        "batches": int(math.ceil(total / batch_size)),
        "includes_disk_read_and_preprocessing": True,
        "includes_model_load_time": False,
        "preprocessing_total_seconds": float(preprocess_s),
        "inference_total_seconds": float(inference_s),
        "end_to_end_total_seconds": float(e2e_s),
        "preprocessing_ms_per_image": float((preprocess_s / total) * 1000.0),
        "inference_ms_per_image": float((inference_s / total) * 1000.0),
        "end_to_end_ms_per_image": float((e2e_s / total) * 1000.0),
        "inference_images_per_second": float(total / inference_s) if inference_s > 0 else float("inf"),
        "end_to_end_images_per_second": float(total / e2e_s) if e2e_s > 0 else float("inf"),
    }

    return {
        "model_id": model_id,
        "score_type": score_type,
        "checkpoint_path": runtime.checkpoint_path.as_posix(),
        "checkpoint_sha256": runtime.checkpoint_sha256,
        "checkpoint_bytes": int(runtime.checkpoint_path.stat().st_size),
        "model_load_seconds": float(model_load_seconds),
        "input_range": None if input_min is None else {"min": float(input_min), "max": float(input_max), "dtype": "float32"},
        "max_softmax_row_sum_error": max_softmax_err,
        "metrics": metrics,
        "batch_latency": batch_latency,
        "single_image_latency": single_latency,
    }
