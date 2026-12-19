"""Train/evaluate Deep CNN baseline for GTSRB43 using decontaminated manifest (DT10 Phase 5)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, f1_score

from src.gtsrb43.deep_cnn import (
    AugmentationConfig,
    DeepCnnConfig,
    ImageDatasetConfig,
    build_augmentation_layers,
    build_deep_cnn_model,
    build_tf_dataset,
    compute_balanced_class_weights,
    config_as_dict,
    ensure_class_id_range,
    evaluate_predictions,
    model_summary_text,
    predict_single_image,
    preprocess_single_image,
    set_global_seed,
    to_serializable,
    verify_split_separation,
)
from src.gtsrb43.hog_features import (
    build_image_paths,
    load_split_manifest,
    select_split,
    validate_expected_split_counts,
)


DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "gtsrb43_track_split_seed42_decontaminated.csv"
DEFAULT_PHASE4_METRICS = PROJECT_ROOT / "reports" / "phase4" / "hog_svm_validation_metrics.json"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "gtsrb43" / "deep_cnn"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "phase5"
DEFAULT_PHASE5_REPORT = PROJECT_ROOT / "PHASE5_DEEP_CNN_REPORT.md"

EXPECTED_SPLIT_COUNTS = {"train": 31221, "validation": 4140, "robustness": 3840}
CLASS_IDS = list(range(43))


class ValidationMacroF1Callback(tf.keras.callbacks.Callback):
    """Compute validation F1-macro each epoch for stable checkpointing."""

    def __init__(self, val_dataset: tf.data.Dataset, y_true: np.ndarray) -> None:
        super().__init__()
        self.val_dataset = val_dataset
        self.y_true = y_true.astype(np.int64, copy=False)
        self.epoch_history: list[dict[str, float | int]] = []

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        logs = logs or {}
        probs = self.model.predict(self.val_dataset, verbose=0)
        y_pred = np.argmax(probs, axis=1)

        macro = float(f1_score(self.y_true, y_pred, average="macro", zero_division=0))
        weighted = float(f1_score(self.y_true, y_pred, average="weighted", zero_division=0))

        logs["val_f1_macro"] = macro
        logs["val_f1_weighted"] = weighted
        self.epoch_history.append({"epoch": int(epoch + 1), "val_f1_macro": macro, "val_f1_weighted": weighted})

        print(f"Epoch {epoch + 1}: val_f1_macro={macro:.6f} val_f1_weighted={weighted:.6f}", flush=True)


class IncrementalHistoryCallback(tf.keras.callbacks.Callback):
    """Persist history JSON, epoch CSV log, and last checkpoint after every epoch."""

    def __init__(
        self,
        history_json_path: Path,
        epoch_csv_path: Path,
        last_model_path: Path,
        f1_callback: ValidationMacroF1Callback,
        prior_history: dict[str, list[float]] | None = None,
        prior_f1_history: list[dict[str, float | int]] | None = None,
        prior_training_seconds: float = 0.0,
    ) -> None:
        super().__init__()
        self.history_json_path = history_json_path
        self.epoch_csv_path = epoch_csv_path
        self.last_model_path = last_model_path
        self.f1_callback = f1_callback
        self.history: dict[str, list[float]] = {
            key: [float(v) for v in values] for key, values in (prior_history or {}).items()
        }
        self.f1_history: list[dict[str, float | int]] = list(prior_f1_history or [])
        self.prior_training_seconds = float(prior_training_seconds)
        self._run_start = 0.0
        self._epoch_start = 0.0

    def on_train_begin(self, logs: dict | None = None) -> None:
        self._run_start = perf_counter()
        self.epoch_csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.epoch_csv_path.is_file():
            with self.epoch_csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    [
                        "epoch",
                        "loss",
                        "accuracy",
                        "val_loss",
                        "val_accuracy",
                        "val_f1_macro",
                        "val_f1_weighted",
                        "learning_rate",
                        "epoch_seconds",
                    ]
                )

    def on_epoch_begin(self, epoch: int, logs: dict | None = None) -> None:
        self._epoch_start = perf_counter()
        self._current_epoch = int(epoch + 1)
        self._total_steps = int(self.params.get("steps") or 0)
        print(f"Starting epoch {self._current_epoch} ({self._total_steps} steps)...", flush=True)

    def on_train_batch_end(self, batch: int, logs: dict | None = None) -> None:
        step = int(batch) + 1
        if step % 100 == 0 or (self._total_steps > 0 and step == self._total_steps):
            elapsed = perf_counter() - self._epoch_start
            eta = (elapsed / step) * (self._total_steps - step) if self._total_steps > 0 else float("nan")
            loss = float((logs or {}).get("loss", float("nan")))
            acc = float((logs or {}).get("accuracy", float("nan")))
            print(
                f"  [Epoch {self._current_epoch}] step {step}/{self._total_steps} "
                f"| loss={loss:.4f} acc={acc:.4f} | elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        logs = logs or {}
        epoch_seconds = perf_counter() - self._epoch_start
        lr = float(self.model.optimizer.learning_rate.numpy())
        for key in ("loss", "accuracy", "val_loss", "val_accuracy", "val_f1_macro", "val_f1_weighted"):
            if key in logs:
                self.history.setdefault(key, []).append(float(logs[key]))
        self.history.setdefault("learning_rate", []).append(lr)
        self.history.setdefault("epoch_seconds", []).append(float(epoch_seconds))

        combined_f1 = self.f1_history + [
            item for item in self.f1_callback.epoch_history if int(item["epoch"]) == int(epoch + 1)
        ]
        self.f1_history = combined_f1

        payload = {
            "history": self.history,
            "validation_f1_epoch_end": self.f1_history,
            "training_seconds": float(self.prior_training_seconds + (perf_counter() - self._run_start)),
        }
        self.history_json_path.write_text(
            json.dumps(to_serializable(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        with self.epoch_csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    int(epoch + 1),
                    f"{float(logs.get('loss', float('nan'))):.6f}",
                    f"{float(logs.get('accuracy', float('nan'))):.6f}",
                    f"{float(logs.get('val_loss', float('nan'))):.6f}",
                    f"{float(logs.get('val_accuracy', float('nan'))):.6f}",
                    f"{float(logs.get('val_f1_macro', float('nan'))):.6f}",
                    f"{float(logs.get('val_f1_weighted', float('nan'))):.6f}",
                    f"{lr:.8f}",
                    f"{epoch_seconds:.2f}",
                ]
            )

        self.model.save(self.last_model_path)
        print(
            f"Epoch {epoch + 1} saved ({epoch_seconds:.1f}s) | "
            f"loss={float(logs.get('loss', float('nan'))):.4f} acc={float(logs.get('accuracy', float('nan'))):.4f} "
            f"val_loss={float(logs.get('val_loss', float('nan'))):.4f} val_acc={float(logs.get('val_accuracy', float('nan'))):.4f} "
            f"val_f1_macro={float(logs.get('val_f1_macro', float('nan'))):.4f} lr={lr:.6g}",
            flush=True,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--phase4-metrics", type=Path, default=DEFAULT_PHASE4_METRICS)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--phase5-report", type=Path, default=DEFAULT_PHASE5_REPORT)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-width", type=int, default=64)
    parser.add_argument("--image-height", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)

    parser.add_argument("--rotation-factor", type=float, default=0.06)
    parser.add_argument("--translation-factor", type=float, default=0.08)
    parser.add_argument("--zoom-factor", type=float, default=0.10)
    parser.add_argument("--contrast-factor", type=float, default=0.10)

    parser.add_argument("--early-stopping-patience", type=int, default=6)
    parser.add_argument("--reduce-lr-patience", type=int, default=3)
    parser.add_argument("--single-latency-samples", type=int, default=150)
    parser.add_argument("--resume", action="store_true", help="Resume training from an existing .keras checkpoint.")
    parser.add_argument("--resume-checkpoint", type=Path, default=None, help="Checkpoint path to resume from.")
    parser.add_argument("--initial-epoch", type=int, default=None, help="Initial epoch index when resuming (0-based).")
    parser.add_argument("--skip-training", action="store_true", help="Evaluate best checkpoint and regenerate reports only.")
    return parser.parse_args(argv)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gather_library_versions() -> dict[str, str]:
    import PIL
    import sklearn

    return {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "pillow": PIL.__version__,
        "matplotlib": plt.matplotlib.__version__,
    }


def render_confusion_matrix(cm: np.ndarray, output: Path, class_ids: list[int]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 12))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_ids)
    disp.plot(ax=ax, cmap="Blues", include_values=False, colorbar=False)
    ax.set_title("Deep CNN - Validation Confusion Matrix (43 classes)")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.tick_params(axis="x", labelrotation=90)
    fig.colorbar(disp.im_, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def render_training_curves(history: dict[str, list[float]], f1_history: list[dict[str, float | int]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history.get("loss", [])) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(epochs, history.get("loss", []), label="train_loss")
    axes[0].plot(epochs, history.get("val_loss", []), label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, history.get("accuracy", []), label="train_acc")
    axes[1].plot(epochs, history.get("val_accuracy", []), label="val_acc")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    if f1_history:
        f1_epochs = [int(x["epoch"]) for x in f1_history]
        f1_macro_values = [float(x["val_f1_macro"]) for x in f1_history]
        f1_weighted_values = [float(x["val_f1_weighted"]) for x in f1_history]
        axes[2].plot(f1_epochs, f1_macro_values, label="val_f1_macro")
        axes[2].plot(f1_epochs, f1_weighted_values, label="val_f1_weighted")
    axes[2].set_title("Validation F1")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("F1")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def phase4_baseline_table(path: Path) -> dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Phase4 metrics not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    inference = payload.get("inference", {})
    return {
        "accuracy": float(metrics["accuracy"]),
        "precision_macro": float(metrics["precision_macro"]),
        "recall_macro": float(metrics["recall_macro"]),
        "f1_macro": float(metrics["f1_macro"]),
        "f1_weighted": float(metrics["f1_weighted"]),
        "seconds_per_image": float(inference.get("seconds_per_image", np.nan)),
        "total_seconds": float(inference.get("total_seconds", np.nan)),
    }


def measure_single_image_latency(
    model: tf.keras.Model,
    sample_paths: list[Path],
    image_cfg: ImageDatasetConfig,
    sample_size: int,
) -> dict[str, Any]:
    if sample_size <= 0 or not sample_paths:
        return {
            "samples": 0,
            "mean_seconds": float("nan"),
            "median_seconds": float("nan"),
            "p95_seconds": float("nan"),
            "preprocess_mean_seconds": float("nan"),
            "preprocess_median_seconds": float("nan"),
            "preprocess_p95_seconds": float("nan"),
            "inference_mean_seconds": float("nan"),
            "inference_median_seconds": float("nan"),
            "inference_p95_seconds": float("nan"),
        }

    # Warm up model graph and PIL path outside timed region
    _ = predict_single_image(model, sample_paths[0], image_cfg)

    chosen = sample_paths[: min(sample_size, len(sample_paths))]
    preprocess_timings: list[float] = []
    inference_timings: list[float] = []
    e2e_timings: list[float] = []
    for path in chosen:
        t0 = perf_counter()
        batch = preprocess_single_image(path, image_cfg)
        t1 = perf_counter()
        _ = model(batch, training=False).numpy()
        t2 = perf_counter()
        preprocess_timings.append(t1 - t0)
        inference_timings.append(t2 - t1)
        e2e_timings.append(t2 - t0)

    def summarize(values: list[float]) -> dict[str, float]:
        arr = np.asarray(values, dtype=np.float64)
        return {
            "mean_seconds": float(arr.mean()),
            "median_seconds": float(np.median(arr)),
            "p95_seconds": float(np.percentile(arr, 95)),
        }

    prep = summarize(preprocess_timings)
    inf = summarize(inference_timings)
    e2e = summarize(e2e_timings)
    return {
        "samples": int(len(chosen)),
        "mean_seconds": e2e["mean_seconds"],
        "median_seconds": e2e["median_seconds"],
        "p95_seconds": e2e["p95_seconds"],
        "preprocess_mean_seconds": prep["mean_seconds"],
        "preprocess_median_seconds": prep["median_seconds"],
        "preprocess_p95_seconds": prep["p95_seconds"],
        "inference_mean_seconds": inf["mean_seconds"],
        "inference_median_seconds": inf["median_seconds"],
        "inference_p95_seconds": inf["p95_seconds"],
    }


def predict_validation_with_timing(
    model: tf.keras.Model,
    val_paths: list[Path],
    image_cfg: ImageDatasetConfig,
) -> tuple[np.ndarray, dict[str, float | None]]:
    """Run streaming batched validation inference while separating preprocessing vs inference time."""
    total = len(val_paths)
    batch_size = int(image_cfg.batch_size)
    probs_chunks: list[np.ndarray] = []

    # Warm up on first image batch
    warm_batch = np.concatenate([preprocess_single_image(p, image_cfg) for p in val_paths[: min(2, total)]], axis=0)
    _ = model(warm_batch, training=False).numpy()

    preprocess_seconds = 0.0
    inference_seconds = 0.0
    overall_start = perf_counter()
    for start in range(0, total, batch_size):
        chunk_paths = val_paths[start : min(total, start + batch_size)]
        t0 = perf_counter()
        batch_x = np.concatenate([preprocess_single_image(p, image_cfg) for p in chunk_paths], axis=0)
        t1 = perf_counter()
        chunk_probs = model(batch_x, training=False).numpy()
        t2 = perf_counter()
        preprocess_seconds += t1 - t0
        inference_seconds += t2 - t1
        probs_chunks.append(chunk_probs)
    wall_seconds = perf_counter() - overall_start
    e2e_seconds = preprocess_seconds + inference_seconds

    probs = np.vstack(probs_chunks).astype(np.float32, copy=False)
    timing = {
        "total_seconds": float(e2e_seconds),
        "wall_seconds": float(wall_seconds),
        "preprocess_total_seconds": float(preprocess_seconds),
        "inference_total_seconds": float(inference_seconds),
        "seconds_per_image": float(e2e_seconds / total),
        "preprocess_seconds_per_image": float(preprocess_seconds / total),
        "inference_seconds_per_image": float(inference_seconds / total),
        "images_per_second": float(total / e2e_seconds) if e2e_seconds > 0 else None,
        "inference_images_per_second": float(total / inference_seconds) if inference_seconds > 0 else None,
    }
    return probs, timing


def write_phase5_report(
    output_path: Path,
    manifest_path: Path,
    manifest_sha256: str,
    split_counts: dict[str, int],
    image_cfg: ImageDatasetConfig,
    aug_cfg: AugmentationConfig,
    cnn_cfg: DeepCnnConfig,
    training_params: dict,
    model_summary_path: Path,
    history_path: Path,
    validation_metrics: dict,
    per_class_df: pd.DataFrame,
    inference_payload: dict,
    single_latency_payload: dict,
    comparison_df: pd.DataFrame,
    artifacts: dict[str, Path],
) -> None:
    weakest = per_class_df.sort_values(["f1_score", "support"], ascending=[True, True]).head(5)
    strongest = per_class_df.sort_values(["f1_score", "support"], ascending=[False, False]).head(5)

    def rows_to_md(frame: pd.DataFrame) -> list[str]:
        lines = ["| class_id | precision | recall | f1_score | support |", "|---:|---:|---:|---:|---:|"]
        for _, row in frame.iterrows():
            lines.append(
                f"| {int(row['class_id'])} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1_score']:.4f} | {int(row['support'])} |"
            )
        return lines

    lines = [
        "# PHASE 5 - DEEP CNN REPORT",
        "",
        "## 1) Mục tiêu",
        "Huấn luyện Deep CNN tùy chỉnh cho GTSRB43 để so sánh công bằng với baseline HOG + LinearSVC của Phase 4, giữ nguyên legacy58 và không dùng official test trong phát triển.",
        "",
        "## 2) Dataset và manifest sử dụng",
        f"- Manifest: `{manifest_path.as_posix()}`",
        f"- Manifest SHA-256: `{manifest_sha256}`",
        f"- Split counts: `{split_counts}`",
        "- Chỉ dùng split train để fit; split validation để chọn checkpoint; split robustness và official test không dùng để tuning.",
        "",
        "## 3) Preprocessing",
        f"- Resize: `{image_cfg.width}x{image_cfg.height}`",
        f"- Channels: `{image_cfg.channels}` (RGB)",
        "- Normalize: `float32 / 255.0`",
        "- Validation giữ ảnh gốc (không augmentation).",
        "",
        "## 4) Augmentation (chỉ train)",
        f"- RandomRotation factor: `{aug_cfg.rotation_factor}`",
        f"- RandomTranslation factor: `{aug_cfg.translation_factor}`",
        f"- RandomZoom factor: `{aug_cfg.zoom_factor}`",
        f"- RandomContrast factor: `{aug_cfg.contrast_factor}`",
        "- Không dùng horizontal flip.",
        "",
        "## 5) Kiến trúc Deep CNN",
        f"- Conv filters theo block: `{list(cnn_cfg.conv_filters)}`",
        f"- Dense head units: `{cnn_cfg.dense_units}`",
        f"- Dropout conv/head: `{cnn_cfg.dropout_conv}` / `{cnn_cfg.dropout_head}`",
        f"- Model summary: `{model_summary_path.as_posix()}`",
        "",
        "## 6) Hyperparameters và huấn luyện",
        f"- Seed: `{training_params['seed']}`",
        f"- Epochs tối đa: `{training_params['epochs']}`",
        f"- Batch size: `{image_cfg.batch_size}`",
        f"- Learning rate ban đầu: `{training_params['learning_rate']}`",
        "- Callback: EarlyStopping + ModelCheckpoint + ReduceLROnPlateau + ValidationMacroF1 callback.",
        f"- Training history: `{history_path.as_posix()}`",
        "",
        "## 7) Kết quả validation",
        f"- Accuracy: `{validation_metrics['accuracy']:.6f}`",
        f"- Precision macro: `{validation_metrics['precision_macro']:.6f}`",
        f"- Recall macro: `{validation_metrics['recall_macro']:.6f}`",
        f"- F1-macro: `{validation_metrics['f1_macro']:.6f}`",
        f"- F1-weighted: `{validation_metrics['f1_weighted']:.6f}`",
        "",
        "## 8) Confusion matrix",
        f"- Confusion matrix 43x43: `{artifacts['confusion_matrix_png'].as_posix()}`",
        "",
        "## 9) Per-class analysis",
        "### 9.1) Top lớp tốt nhất (theo F1)",
        *rows_to_md(strongest),
        "",
        "### 9.2) Top lớp yếu nhất (theo F1)",
        *rows_to_md(weakest),
        "",
        "## 10) So sánh với HOG + LinearSVC (Phase 4)",
        "| Model | Accuracy | Precision macro | Recall macro | F1-macro | F1-weighted | Sec/Image (validation) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for _, row in comparison_df.iterrows():
        lines.append(
            f"| {row['model']} | {row['accuracy']:.6f} | {row['precision_macro']:.6f} | {row['recall_macro']:.6f} | "
            f"{row['f1_macro']:.6f} | {row['f1_weighted']:.6f} | {row['seconds_per_image']:.8f} |"
        )

    lines.extend(
        [
            "",
            "## 11) Inference latency (tách preprocessing vs inference)",
            f"- Validation preprocessing total: `{inference_payload['preprocess_total_seconds']:.6f}` seconds (`{inference_payload['preprocess_seconds_per_image']:.8f}` s/image)",
            f"- Validation inference total: `{inference_payload['inference_total_seconds']:.6f}` seconds (`{inference_payload['inference_seconds_per_image']:.8f}` s/image)",
            f"- Validation end-to-end total: `{inference_payload['total_seconds']:.6f}` seconds (`{inference_payload['seconds_per_image']:.8f}` s/image)",
            f"- Validation throughput (end-to-end): `{inference_payload['images_per_second']:.2f}` images/second",
            f"- Validation throughput (inference only): `{inference_payload['inference_images_per_second']:.2f}` images/second",
            f"- Single-image preprocessing mean / median / p95: `{single_latency_payload['preprocess_mean_seconds']:.8f}` / `{single_latency_payload['preprocess_median_seconds']:.8f}` / `{single_latency_payload['preprocess_p95_seconds']:.8f}` seconds (n={single_latency_payload['samples']})",
            f"- Single-image inference mean / median / p95: `{single_latency_payload['inference_mean_seconds']:.8f}` / `{single_latency_payload['inference_median_seconds']:.8f}` / `{single_latency_payload['inference_p95_seconds']:.8f}` seconds (n={single_latency_payload['samples']})",
            f"- Single-image end-to-end mean / median / p95: `{single_latency_payload['mean_seconds']:.8f}` / `{single_latency_payload['median_seconds']:.8f}` / `{single_latency_payload['p95_seconds']:.8f}` seconds (n={single_latency_payload['samples']})",
            "",
            "## 12) Artifacts",
            f"- Best model: `{artifacts['best_model'].as_posix()}`",
            f"- Last model: `{artifacts['last_model'].as_posix()}`",
            f"- Metadata: `{artifacts['metadata_json'].as_posix()}`",
            f"- Validation metrics JSON: `{artifacts['metrics_json'].as_posix()}`",
            f"- Classification report CSV: `{artifacts['class_report_csv'].as_posix()}`",
            f"- Training curves: `{artifacts['training_curves_png'].as_posix()}`",
            f"- Comparison CSV: `{artifacts['comparison_csv'].as_posix()}`",
            "",
            "## 13) Hạn chế",
            "- Huấn luyện trên CPU TensorFlow Windows nên thời gian train/inference có thể khác môi trường GPU.",
            "- Mô hình Deep CNN custom chưa dùng transfer learning; độ chính xác có thể còn thua mô hình backbone lớn hơn.",
            "- So sánh hiện tại mới trên validation; official test chưa được dùng trong Phase 5 theo đúng policy.",
            "",
            "## 14) Đề xuất cho Phase 6",
            "- Triển khai MobileNetV2 transfer learning cùng manifest và cùng protocol đo để so sánh công bằng.",
            "- Giữ lại pipeline đánh giá hiện tại để tái sử dụng cho bảng so sánh 3 mô hình.",
            "",
        ]
    )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    set_global_seed(int(args.seed))

    manifest_path = args.manifest.resolve()
    split_frame = load_split_manifest(manifest_path)
    split_counts = validate_expected_split_counts(split_frame, EXPECTED_SPLIT_COUNTS)

    train_df = select_split(split_frame, "train")
    val_df = select_split(split_frame, "validation")

    train_labels = train_df["class_id"].to_numpy(dtype=np.int64)
    val_labels = val_df["class_id"].to_numpy(dtype=np.int64)
    ensure_class_id_range(train_labels, 0, 42)
    ensure_class_id_range(val_labels, 0, 42)

    train_paths = build_image_paths(train_df, PROJECT_ROOT)
    val_paths = build_image_paths(val_df, PROJECT_ROOT)
    verify_split_separation(train_paths, val_paths)

    image_cfg = ImageDatasetConfig(
        width=int(args.image_width),
        height=int(args.image_height),
        channels=3,
        batch_size=int(args.batch_size),
        num_classes=43,
    )
    aug_cfg = AugmentationConfig(
        rotation_factor=float(args.rotation_factor),
        translation_factor=float(args.translation_factor),
        zoom_factor=float(args.zoom_factor),
        contrast_factor=float(args.contrast_factor),
    )
    cnn_cfg = DeepCnnConfig()

    train_ds = build_tf_dataset(train_paths, train_labels, image_cfg, training=True, seed=int(args.seed))
    val_ds = build_tf_dataset(val_paths, val_labels, image_cfg, training=False, seed=int(args.seed))

    model_dir = args.model_dir.resolve()
    report_dir = args.report_dir.resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    best_model_path = model_dir / "deep_cnn_best.keras"
    last_model_path = model_dir / "deep_cnn_last.keras"
    metadata_path = model_dir / "deep_cnn_metadata.json"
    summary_path = model_dir / "deep_cnn_model_summary.txt"

    metrics_json_path = report_dir / "deep_cnn_validation_metrics.json"
    class_report_csv_path = report_dir / "deep_cnn_validation_classification_report.csv"
    history_json_path = report_dir / "deep_cnn_training_history.json"
    epoch_csv_path = report_dir / "deep_cnn_epoch_log.csv"
    confusion_matrix_path = report_dir / "deep_cnn_confusion_matrix_validation.png"
    training_curves_path = report_dir / "deep_cnn_training_curves.png"
    comparison_csv_path = report_dir / "phase4_phase5_comparison.csv"

    resumed_info: dict[str, Any] = {"resumed": False}
    prior_history: dict[str, list[float]] = {}
    prior_f1_history: list[dict[str, float | int]] = []
    prior_training_seconds = 0.0
    training_seconds = 0.0
    initial_epoch = 0
    best_f1_threshold: float | None = None

    if args.skip_training:
        if not best_model_path.is_file():
            raise FileNotFoundError(f"Cannot skip training; best model not found: {best_model_path}")
        if history_json_path.is_file():
            hist_data = json.loads(history_json_path.read_text(encoding="utf-8"))
            prior_history = hist_data.get("history", {})
            prior_f1_history = hist_data.get("validation_f1_epoch_end", [])
            training_seconds = float(hist_data.get("training_seconds", 0.0))
        history_payload = {
            "history": prior_history,
            "validation_f1_epoch_end": prior_f1_history,
            "training_seconds": training_seconds,
        }
        val_f1_callback = ValidationMacroF1Callback(val_ds, val_labels)
        val_f1_callback.epoch_history = prior_f1_history
        resumed_info = {"resumed": True, "skip_training": True, "checkpoint": str(best_model_path.as_posix())}
    else:
        if args.resume:
            resume_path = (args.resume_checkpoint or best_model_path).resolve()
            if not resume_path.is_file():
                raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
            model = tf.keras.models.load_model(resume_path)
            if tuple(model.output_shape)[1] != 43:
                raise ValueError(f"Resumed model output shape {model.output_shape} != (*, 43)")
            steps_per_epoch = int(math.ceil(len(train_df) / image_cfg.batch_size))
            opt_iters = int(model.optimizer.iterations.numpy()) if model.optimizer is not None else 0
            inferred_epoch = int(round(opt_iters / steps_per_epoch)) if steps_per_epoch > 0 else 0
            initial_epoch = int(args.initial_epoch) if args.initial_epoch is not None else inferred_epoch

            eval_res = model.evaluate(val_ds, verbose=0, return_dict=True)
            pre_probs = model.predict(val_ds, verbose=0)
            pre_pred = np.argmax(pre_probs, axis=1)
            pre_f1_macro = float(f1_score(val_labels, pre_pred, average="macro", zero_division=0))
            pre_f1_weighted = float(f1_score(val_labels, pre_pred, average="weighted", zero_division=0))
            best_f1_threshold = pre_f1_macro

            resumed_info = {
                "resumed": True,
                "checkpoint_path": str(resume_path.as_posix()),
                "checkpoint_sha256": sha256_file(resume_path),
                "optimizer_iterations": opt_iters,
                "initial_epoch": initial_epoch,
                "pre_resume_learning_rate": float(model.optimizer.learning_rate.numpy()),
                "pre_resume_val_loss": float(eval_res.get("loss", float("nan"))),
                "pre_resume_val_accuracy": float(eval_res.get("accuracy", float("nan"))),
                "pre_resume_val_f1_macro": pre_f1_macro,
                "pre_resume_val_f1_weighted": pre_f1_weighted,
            }
            print(
                f"Resuming from {resume_path.name} (iters={opt_iters}, initial_epoch={initial_epoch}, "
                f"pre_val_loss={resumed_info['pre_resume_val_loss']:.4f}, "
                f"pre_val_acc={resumed_info['pre_resume_val_accuracy']:.4f}, "
                f"pre_val_f1_macro={pre_f1_macro:.4f}, lr={resumed_info['pre_resume_learning_rate']:.6g})",
                flush=True,
            )
            if history_json_path.is_file():
                hist_data = json.loads(history_json_path.read_text(encoding="utf-8"))
                prior_history = hist_data.get("history", {})
                prior_f1_history = hist_data.get("validation_f1_epoch_end", [])
                prior_training_seconds = float(hist_data.get("training_seconds", 0.0))
            elif initial_epoch >= 1:
                prior_history = {
                    "loss": [float("nan")],
                    "accuracy": [float("nan")],
                    "val_loss": [resumed_info["pre_resume_val_loss"]],
                    "val_accuracy": [resumed_info["pre_resume_val_accuracy"]],
                    "val_f1_macro": [pre_f1_macro],
                    "val_f1_weighted": [pre_f1_weighted],
                    "learning_rate": [resumed_info["pre_resume_learning_rate"]],
                    "epoch_seconds": [float("nan")],
                }
                prior_f1_history = [
                    {
                        "epoch": initial_epoch,
                        "val_f1_macro": pre_f1_macro,
                        "val_f1_weighted": pre_f1_weighted,
                    }
                ]
        else:
            augmentation = build_augmentation_layers(aug_cfg, seed=int(args.seed))
            model = build_deep_cnn_model(image_cfg, cnn_cfg, augmentation=augmentation)

            optimizer = tf.keras.optimizers.Adam(learning_rate=float(args.learning_rate))
            model.compile(
                optimizer=optimizer,
                loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
            )

        # Quick shape sanity check
        first_batch_x, _ = next(iter(train_ds.take(1)))
        first_logits = model(first_batch_x[:2], training=False)
        if tuple(first_logits.shape)[1] != 43:
            raise ValueError(f"Unexpected output shape {tuple(first_logits.shape)}; expected (*, 43)")

        class_weights = compute_balanced_class_weights(train_labels, num_classes=43)

        val_f1_callback = ValidationMacroF1Callback(val_ds, val_labels)
        incremental_callback = IncrementalHistoryCallback(
            history_json_path=history_json_path,
            epoch_csv_path=epoch_csv_path,
            last_model_path=last_model_path,
            f1_callback=val_f1_callback,
            prior_history=prior_history,
            prior_f1_history=prior_f1_history,
            prior_training_seconds=prior_training_seconds,
        )

        callbacks: list[tf.keras.callbacks.Callback] = [
            val_f1_callback,
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(best_model_path),
                monitor="val_f1_macro",
                mode="max",
                save_best_only=True,
                initial_value_threshold=best_f1_threshold,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_f1_macro",
                mode="max",
                patience=int(args.early_stopping_patience),
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_f1_macro",
                mode="max",
                factor=0.5,
                patience=int(args.reduce_lr_patience),
                min_lr=1e-6,
                verbose=1,
            ),
            incremental_callback,
        ]

        train_start = perf_counter()
        model.fit(
            train_ds,
            validation_data=val_ds,
            initial_epoch=initial_epoch,
            epochs=int(args.epochs),
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=2,
        )
        training_seconds = prior_training_seconds + (perf_counter() - train_start)

        model.save(last_model_path)

        history_payload = {
            "history": incremental_callback.history,
            "validation_f1_epoch_end": incremental_callback.f1_history,
            "training_seconds": float(training_seconds),
        }
        history_json_path.write_text(
            json.dumps(to_serializable(history_payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    best_model = tf.keras.models.load_model(best_model_path)

    val_probs, inference_payload = predict_validation_with_timing(best_model, val_paths, image_cfg)
    val_pred = np.argmax(val_probs, axis=1)

    metrics = evaluate_predictions(val_labels, val_pred, CLASS_IDS)
    per_class_rows = []
    for class_id in CLASS_IDS:
        row = metrics["classification_report"].get(str(class_id), {})
        per_class_rows.append(
            {
                "class_id": int(class_id),
                "precision": float(row.get("precision", 0.0)),
                "recall": float(row.get("recall", 0.0)),
                "f1_score": float(row.get("f1-score", 0.0)),
                "support": int(row.get("support", 0)),
            }
        )
    per_class_df = pd.DataFrame(per_class_rows)

    single_latency = measure_single_image_latency(
        best_model,
        val_paths,
        image_cfg=image_cfg,
        sample_size=int(args.single_latency_samples),
    )

    render_confusion_matrix(np.asarray(metrics["confusion_matrix"], dtype=np.int64), confusion_matrix_path, CLASS_IDS)
    render_training_curves(
        history_payload["history"], history_payload.get("validation_f1_epoch_end", []), training_curves_path
    )

    class_report_df = pd.DataFrame(metrics["classification_report"]).transpose()
    class_report_df.to_csv(class_report_csv_path, index=True)

    phase4_baseline = phase4_baseline_table(args.phase4_metrics.resolve())
    comparison_df = pd.DataFrame(
        [
            {"model": "HOG + LinearSVC (Phase 4)", **phase4_baseline},
            {
                "model": "Deep CNN (Phase 5)",
                "accuracy": float(metrics["accuracy"]),
                "precision_macro": float(metrics["precision_macro"]),
                "recall_macro": float(metrics["recall_macro"]),
                "f1_macro": float(metrics["f1_macro"]),
                "f1_weighted": float(metrics["f1_weighted"]),
                "seconds_per_image": float(inference_payload["seconds_per_image"]),
                "total_seconds": float(inference_payload["total_seconds"]),
            },
        ]
    )
    comparison_df.to_csv(comparison_csv_path, index=False)

    validation_payload = {
        "metrics": metrics,
        "inference": inference_payload,
        "single_image_latency": single_latency,
        "training_seconds": float(training_seconds),
        "training_epochs_completed": int(len(history_payload["history"].get("loss", []))),
        "resumed_info": resumed_info,
    }
    metrics_json_path.write_text(json.dumps(to_serializable(validation_payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary_text = model_summary_text(best_model)
    summary_path.write_text(summary_text, encoding="utf-8")

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_path": str(manifest_path.as_posix()),
        "manifest_sha256": sha256_file(manifest_path),
        "split_counts": split_counts,
        "class_ids": CLASS_IDS,
        "seed": int(args.seed),
        "configs": config_as_dict(image_cfg, aug_cfg, cnn_cfg),
        "training": {
            "epochs_max": int(args.epochs),
            "epochs_completed": int(len(history_payload["history"].get("loss", []))),
            "batch_size": int(image_cfg.batch_size),
            "learning_rate": float(args.learning_rate),
            "early_stopping_patience": int(args.early_stopping_patience),
            "reduce_lr_patience": int(args.reduce_lr_patience),
            "class_weight": compute_balanced_class_weights(train_labels, num_classes=43),
            "callbacks_monitor": "val_f1_macro",
            "resumed_info": resumed_info,
        },
        "validation_metrics": {
            key: value
            for key, value in metrics.items()
            if key not in {"classification_report", "classification_report_text", "confusion_matrix"}
        },
        "latency": {
            "validation_preprocess_total_seconds": inference_payload["preprocess_total_seconds"],
            "validation_inference_total_seconds": inference_payload["inference_total_seconds"],
            "validation_total_seconds": inference_payload["total_seconds"],
            "validation_preprocess_seconds_per_image": inference_payload["preprocess_seconds_per_image"],
            "validation_inference_seconds_per_image": inference_payload["inference_seconds_per_image"],
            "validation_seconds_per_image": inference_payload["seconds_per_image"],
            "validation_images_per_second": inference_payload["images_per_second"],
            "validation_inference_images_per_second": inference_payload["inference_images_per_second"],
            "single_image_preprocess_mean_seconds": single_latency["preprocess_mean_seconds"],
            "single_image_preprocess_median_seconds": single_latency["preprocess_median_seconds"],
            "single_image_preprocess_p95_seconds": single_latency["preprocess_p95_seconds"],
            "single_image_inference_mean_seconds": single_latency["inference_mean_seconds"],
            "single_image_inference_median_seconds": single_latency["inference_median_seconds"],
            "single_image_inference_p95_seconds": single_latency["inference_p95_seconds"],
            "single_image_mean_seconds": single_latency["mean_seconds"],
            "single_image_median_seconds": single_latency["median_seconds"],
            "single_image_p95_seconds": single_latency["p95_seconds"],
            "single_image_samples": single_latency["samples"],
        },
        "library_versions": gather_library_versions(),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "tensorflow_gpu_devices": [str(device) for device in tf.config.list_physical_devices("GPU")],
        },
        "policy": {
            "legacy58_mixed": False,
            "official_test_used_for_training_or_tuning": False,
            "robustness_used_for_tuning": False,
            "horizontal_flip_used": False,
            "augmentation_on_validation_or_robustness": False,
        },
    }
    metadata_path.write_text(json.dumps(to_serializable(metadata), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    artifacts = {
        "best_model": best_model_path,
        "last_model": last_model_path,
        "metadata_json": metadata_path,
        "metrics_json": metrics_json_path,
        "class_report_csv": class_report_csv_path,
        "confusion_matrix_png": confusion_matrix_path,
        "training_curves_png": training_curves_path,
        "comparison_csv": comparison_csv_path,
        "epoch_log_csv": epoch_csv_path,
    }

    write_phase5_report(
        output_path=args.phase5_report.resolve(),
        manifest_path=manifest_path,
        manifest_sha256=sha256_file(manifest_path),
        split_counts=split_counts,
        image_cfg=image_cfg,
        aug_cfg=aug_cfg,
        cnn_cfg=cnn_cfg,
        training_params={"seed": int(args.seed), "epochs": int(args.epochs), "learning_rate": float(args.learning_rate)},
        model_summary_path=summary_path,
        history_path=history_json_path,
        validation_metrics=metrics,
        per_class_df=per_class_df,
        inference_payload=inference_payload,
        single_latency_payload=single_latency,
        comparison_df=comparison_df,
        artifacts=artifacts,
    )

    print(f"Manifest: {manifest_path}")
    print(f"Split counts: {split_counts}")
    print(f"Train rows: {len(train_df)} | Validation rows: {len(val_df)}")
    print(f"Training seconds: {training_seconds:.2f}")
    print(f"Validation accuracy: {metrics['accuracy']:.6f}")
    print(f"Validation f1_macro: {metrics['f1_macro']:.6f}")
    print(f"Best model: {best_model_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Report: {args.phase5_report.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
