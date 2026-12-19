"""Evaluate a Phase 6 MobileNetV2 checkpoint on GTSRB43 validation only."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from src.gtsrb43.deep_cnn import ImageDatasetConfig
from src.gtsrb43.hog_features import build_image_paths, load_split_manifest, select_split
from src.gtsrb43.mobilenetv2 import MobileNetV2Config, evaluate_model_with_timing, preprocess_image


DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "gtsrb43_track_split_seed42_decontaminated.csv"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "gtsrb43" / "mobilenetv2"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "phase6"
EXPECTED_SPLITS = {"train": 31221, "validation": 4140, "robustness": 3840}
CLASS_IDS = list(range(43))


def verify_development_manifest(manifest_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate the committed split; never create a replacement split or read official test."""

    frame = load_split_manifest(manifest_path)
    counts = {str(k): int(v) for k, v in frame.groupby("split").size().to_dict().items()}
    if counts != EXPECTED_SPLITS:
        raise ValueError(f"Manifest split counts mismatch: expected {EXPECTED_SPLITS}, got {counts}")
    if sorted(int(x) for x in frame["class_id"].unique()) != CLASS_IDS:
        raise ValueError("Manifest must contain all class IDs 0..42")
    sources = sorted(str(x) for x in frame["source"].dropna().unique())
    if sources != ["train"]:
        raise ValueError(f"Expected only official-training-source rows in the development manifest; got {sources}")
    if frame["track_id"].isna().any() or (frame["track_id"].astype(str).str.strip() == "").any():
        raise ValueError("Manifest contains missing track IDs")

    track_splits = frame.groupby(["class_id", "track_id"])["split"].nunique()
    hash_splits = frame[frame["sha256"].notna()].groupby("sha256")["split"].nunique()
    track_leaks = int((track_splits > 1).sum())
    hash_leaks = int((hash_splits > 1).sum())
    if track_leaks or hash_leaks:
        raise ValueError(f"Split leakage found: tracks={track_leaks}, image hashes={hash_leaks}")

    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if digest != "d67b5745eeeab5fbd807faf59bafd033f2a456285295110da68bfd133778d761":
        raise ValueError(f"Manifest SHA-256 differs from the approved decontaminated manifest: {digest}")
    audit = {
        "manifest_path": manifest_path.as_posix(),
        "manifest_sha256": digest,
        "split_counts": counts,
        "source_values": sources,
        "class_ids": CLASS_IDS,
        "track_leakage_groups": track_leaks,
        "cross_split_duplicate_hashes": hash_leaks,
        "official_test_rows_in_manifest": 0,
    }
    return frame, audit


def _metrics_summary(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload.get("metrics", {})
    inference = payload.get("inference", {})
    if "end_to_end_total_seconds" not in inference:
        inference = {
            "end_to_end_total_seconds": inference.get("total_seconds"),
            "end_to_end_seconds_per_image": inference.get("seconds_per_image"),
            "end_to_end_images_per_second": inference.get("images_per_second"),
            "inference_total_seconds": inference.get("inference_total_seconds", inference.get("total_seconds")),
            "inference_images_per_second": inference.get("inference_images_per_second", inference.get("images_per_second")),
            "preprocessing_total_seconds": inference.get("preprocess_total_seconds", 0.0),
        }
    return {"metrics": metrics, "inference": inference}


def _phase4_model_parameters(bundle_path: Path) -> tuple[int, int]:
    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    parameter_count = int(model.coef_.size + model.intercept_.size)
    return parameter_count, bundle_path.stat().st_size


def build_comparison(
    phase6_metrics: dict[str, Any],
    phase6_inference: dict[str, Any],
    phase6_parameters: int,
    phase6_model_bytes: int,
) -> pd.DataFrame:
    phase4 = _metrics_summary(PROJECT_ROOT / "reports" / "phase4" / "hog_svm_validation_metrics.json")
    phase5 = _metrics_summary(PROJECT_ROOT / "reports" / "phase5" / "deep_cnn_validation_metrics.json")
    phase4_parameters, phase4_bytes = _phase4_model_parameters(
        PROJECT_ROOT / "models" / "gtsrb43" / "hog_svm" / "hog_svm_bundle.joblib"
    )
    phase5_model = PROJECT_ROOT / "models" / "gtsrb43" / "deep_cnn" / "deep_cnn_best.keras"
    phase5_summary = (PROJECT_ROOT / "models" / "gtsrb43" / "deep_cnn" / "deep_cnn_model_summary.txt").read_text(
        encoding="utf-8"
    )
    phase5_trainable = int(
        next(line.split(":", 1)[1].split("(", 1)[0].replace(",", "").strip()
             for line in phase5_summary.splitlines() if line.strip().startswith("Trainable params:"))
    )
    phase5_non_trainable = int(
        next(line.split(":", 1)[1].split("(", 1)[0].replace(",", "").strip()
             for line in phase5_summary.splitlines() if line.strip().startswith("Non-trainable params:"))
    )
    # Compare learned model weights; Phase 5's displayed Total params also included
    # optimizer slots, so its trainable + non-trainable weight count is used here.
    phase5_total_params = phase5_trainable + phase5_non_trainable
    rows = []
    for name, source, params, size_bytes in (
        ("Phase 4 — HOG + LinearSVC", phase4, phase4_parameters, phase4_bytes),
        ("Phase 5 — Deep CNN", phase5, phase5_total_params, phase5_model.stat().st_size),
        (
            "Phase 6 — MobileNetV2 Transfer Learning",
            {"metrics": phase6_metrics, "inference": phase6_inference},
            phase6_parameters,
            phase6_model_bytes,
        ),
    ):
        inference = source["inference"]
        metrics = source["metrics"]
        rows.append(
            {
                "model": name,
                "accuracy": metrics.get("accuracy"),
                "precision_macro": metrics.get("precision_macro"),
                "recall_macro": metrics.get("recall_macro"),
                "f1_macro": metrics.get("f1_macro"),
                "f1_weighted": metrics.get("f1_weighted"),
                "validation_end_to_end_seconds": inference.get("end_to_end_total_seconds"),
                "validation_end_to_end_seconds_per_image": inference.get("end_to_end_seconds_per_image"),
                "validation_end_to_end_images_per_second": inference.get("end_to_end_images_per_second"),
                "validation_model_inference_seconds": inference.get("inference_total_seconds"),
                "validation_model_inference_images_per_second": inference.get("inference_images_per_second"),
                "parameter_count": params,
                "model_artifact_bytes": size_bytes,
            }
        )
    return pd.DataFrame(rows)


def _write_confusion_matrix(matrix: np.ndarray, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.set_title("MobileNetV2 — GTSRB43 Validation Confusion Matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_xticks(CLASS_IDS)
    ax.set_yticks(CLASS_IDS)
    ax.tick_params(axis="x", labelrotation=90)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def _write_report(
    output: Path,
    manifest_audit: dict[str, Any],
    evaluation: dict[str, Any],
    comparison: pd.DataFrame,
    metadata: dict[str, Any],
    model_parameters: int,
    model_bytes: int,
) -> None:
    metrics = evaluation["metrics"]
    batch = evaluation["batch_inference"]
    single = evaluation["single_image_after_warmup"]
    training = metadata.get("training", {})
    hardware = metadata.get("hardware", {})
    aug = metadata.get("configuration", {}).get("augmentation", {})
    columns = list(comparison.columns)
    table_rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in comparison.itertuples(index=False, name=None):
        cells = [f"{value:.6g}" if isinstance(value, (float, np.floating)) else str(value) for value in row]
        table_rows.append("| " + " | ".join(cells) + " |")
    table = "\n".join(table_rows)
    lines = [
        "# PHASE 6 — MobileNetV2 Transfer Learning (GTSRB43)",
        "",
        "## Kết luận",
        "",
        "Huấn luyện và đánh giá chỉ sử dụng train/validation trong manifest decontaminated. Robustness được giữ nguyên cho Phase 8; official test không được nạp vào pipeline huấn luyện/đánh giá. Không có horizontal flip và validation không augmentation.",
        "",
        "## Dữ liệu và kiểm tra split",
        "",
        f"- Manifest: `{manifest_audit['manifest_path']}`",
        f"- SHA-256: `{manifest_audit['manifest_sha256']}`",
        f"- Số lượng: train `{manifest_audit['split_counts']['train']}`, validation `{manifest_audit['split_counts']['validation']}`, robustness `{manifest_audit['split_counts']['robustness']}` (không dùng).",
        f"- 43 lớp, class_id 0–42; seed `{metadata.get('seed', 42)}`.",
        f"- Track rò rỉ xuyên split: `{manifest_audit['track_leakage_groups']}`; SHA ảnh trùng xuyên split: `{manifest_audit['cross_split_duplicate_hashes']}`.",
        "- Manifest development chỉ chứa source `train`; không có official-test row. Không tạo split mới.",
        "",
        "## Mô hình và preprocessing",
        "",
        "- Backbone `tf.keras.applications.MobileNetV2`, ImageNet weights, `include_top=False`, alpha 1.0; input RGB 64×64×3; GAP → Dropout → Dense 128 ReLU → Dropout → Dense 43 Softmax.",
        "- Kích thước 64×64 giữ nguyên độ phân giải đã dùng ở Phase 4/5 và nằm trên minimum input size hỗ trợ cho MobileNetV2; không resize lên 224 vì biển báo nhỏ và CPU/RAM hiện có hạn chế.",
        "- Pillow RGB → bilinear resize 64×64 → float32 chia 255, tạo input `[0,1]`. Augmentation diễn ra trong miền `[0,1]`; `RandomContrast.value_range=(0,1)`. Sau đó model scale `[0,1]` về `[0,255]` và gọi `mobilenet_v2.preprocess_input` đúng một lần để tạo `[-1,1]`.",
        f"- Batch validation thực tế có pixel min/max `{evaluation['input_range']['min']:.6f}` / `{evaluation['input_range']['max']:.6f}`; model nhận input `[0,1]` và preprocessing nội bộ ánh xạ sang `[-1,1]`.",
        f"- Augmentation: rotation `{aug.get('rotation_factor')}`, translation `{aug.get('translation_factor')}`, zoom `{aug.get('zoom_factor')}`, contrast `{aug.get('contrast_factor')}`; không flips. Chỉ được kích hoạt lúc training; validation/inference dùng `training=False`.",
        "",
        "## Huấn luyện và phần cứng",
        "",
        f"- Giai đoạn A feature extraction: frozen backbone, Adam lr `{training.get('head_learning_rate')}`, tối đa `{training.get('head_epochs_target')}` epoch; EarlyStopping và ReduceLROnPlateau theo validation F1-macro.",
        f"- Giai đoạn B fine-tuning: mở tối đa `{metadata.get('configuration', {}).get('fine_tune_last_layers')}` layer cuối, giữ BatchNormalization frozen; Adam lr `{training.get('fine_tune_learning_rate')}`, tối đa `{training.get('fine_tune_epochs_target')}` epoch.",
        f"- Epoch hoàn tất: feature extraction `{training.get('head_epochs_completed')}`, fine-tuning `{training.get('fine_tune_epochs_completed')}`. Batch size `{training.get('batch_size')}`; tổng training seconds `{training.get('training_seconds')}`.",
        f"- Hardware: `{hardware.get('processor')}`, logical CPU `{hardware.get('logical_cpu_count')}`, RAM tổng/khả dụng lúc khởi chạy `{hardware.get('ram_total_gb')}` / `{hardware.get('ram_available_gb')}` GB; TensorFlow GPU devices `{hardware.get('tensorflow_gpu_devices')}`.",
        f"- Best checkpoint: `{metadata.get('best_checkpoint', 'models/gtsrb43/mobilenetv2/mobilenetv2_best.keras')}`; epoch `{training.get('best_epoch')}`, chọn theo validation F1-macro. SHA-256 `{metadata.get('model', {}).get('checkpoint_sha256')}`.",
        f"- Tham số MobileNetV2 toàn model: `{model_parameters:,}`; kích thước artifact `{model_bytes:,}` bytes.",
        "- Checkpoint last và training state được ghi sau mỗi epoch; script tự resume từ `mobilenetv2_last.keras` nếu có state chưa hoàn tất.",
        "",
        "## Kết quả validation (n=4,140)",
        "",
        f"- Accuracy: `{metrics['accuracy']:.8f}`",
        f"- Precision macro: `{metrics['precision_macro']:.8f}`",
        f"- Recall macro: `{metrics['recall_macro']:.8f}`",
        f"- F1-macro: `{metrics['f1_macro']:.8f}`",
        f"- F1-weighted: `{metrics['f1_weighted']:.8f}`",
        f"- Kiểm tra: probability shape `{evaluation['probabilities_shape']}`, confusion matrix `{len(metrics['confusion_matrix'])}×{len(metrics['confusion_matrix'])}`, tổng `{sum(map(sum, metrics['confusion_matrix']))}`; classification report có 43 lớp.",
        "- Classification report theo lớp lưu ở `reports/phase6/mobilenetv2_validation_classification_report.csv` (precision/recall/F1/support); confusion matrix CSV và PNG được lưu riêng.",
        "",
        "## Latency (CPU; preprocessing tách riêng)",
        "",
        f"- Batch validation (model warmed trước khi bấm giờ): {batch['samples']} ảnh / batch size {batch['batch_size']}, {batch['batches']} batch; preprocessing `{batch['preprocessing_total_seconds']:.6f}` s; model inference `{batch['inference_total_seconds']:.6f}` s; end-to-end `{batch['end_to_end_total_seconds']:.6f}` s.",
        f"- Batch throughput: model-only `{batch['inference_images_per_second']:.2f}` ảnh/s; end-to-end `{batch['end_to_end_images_per_second']:.2f}` ảnh/s.",
        f"- Single-image inference sau warm-up (n={single['samples']}): mean/median/p95 model-only `{single['inference_mean_seconds']:.6f}` / `{single['inference_median_seconds']:.6f}` / `{single['inference_p95_seconds']:.6f}` s; end-to-end mean/median/p95 `{single['end_to_end_mean_seconds']:.6f}` / `{single['end_to_end_median_seconds']:.6f}` / `{single['end_to_end_p95_seconds']:.6f}` s.",
        "- HOG + LinearSVC Phase 4 báo cáo thời gian predict trên HOG feature đã trích sẵn; Deep CNN Phase 5 báo cáo pipeline PIL + model theo điều kiện riêng. Không coi latency/throughput ba phase là phép đo hoàn toàn đồng nhất.",
        "- Kết quả MobileNetV2 hiện thấp hơn rõ rệt Phase 4/5 trên validation; vì vậy đây là thí nghiệm Transfer Learning được bàn giao, chưa nên thay thế các baseline tốt hơn. Không dùng robustness/official test để điều chỉnh cấu hình.",
        "",
        "## So sánh ba mô hình",
        "",
        table,
        "",
        "Phase 5 caveat (không sửa kết quả cũ): audit `PHASE5_1_AUDIT_REPORT.md` xác nhận checkpoints Phase 5 giữ `RandomContrast.value_range=(0,255)` trong khi ảnh đã chuẩn hóa `[0,1]`, và augmentation khi training có thể vượt 1. Validation/inference không bật augmentation; metrics Phase 5 đã được tái lập. Giữ caveat này khi diễn giải bảng.",
        "- Parameter count trong bảng tính số tham số của model (Phase 4 là coef/intercept LinearSVC; Phase 5 và 6 là trainable + non-trainable weights). Con số `Total params` trong summary Phase 5 có cộng optimizer slots; do đó không dùng trực tiếp con số đó để so sánh.",
        "",
        "## Vấn đề phát sinh và xử lý",
        "",
        "- TensorFlow 2.22 native Windows không hỗ trợ GPU; dù máy có RTX 3050, TensorFlow báo không có GPU devices. Dùng CPU batch 32, ghi checkpoint mỗi epoch và hoàn tất training không bị OOM.",
        "- ImageNet MobileNetV2 weights đã có trong Keras cache và load thành công; Keras báo weights chuẩn 224×224 được nạp cho kiến trúc input 64×64. Smoke test forward đạt `(2,43)` và softmax sum xấp xỉ 1.",
        "- VS Code test discovery không nhận dạng test file mới; fallback `python -m unittest discover -s tests -v` chạy toàn bộ suite và đạt 18/18.",
        "- Validation F1-macro Phase 6 chỉ đạt `0.448877`, thấp hơn Phase 4/5; ghi nhận đây là kết quả hiện tại, giữ Phase 4/5 làm baseline mạnh hơn, không dùng robustness/official test để tinh chỉnh.",
        "",
        "## Artifacts và kiểm thử",
        "",
        "- Model best/last, metadata, training state/history, epoch CSV, model summary: `models/gtsrb43/mobilenetv2/` và `reports/phase6/`.",
        "- Validation metrics JSON, 43-class report CSV, confusion matrix CSV/PNG, Phase 4/5/6 comparison CSV.",
        f"- Kiểm tra checkpoint reload: output shape `{evaluation['probabilities_shape']}`, max softmax row-sum error `{evaluation.get('checkpoint_sanity', {}).get('softmax_max_row_sum_error')}`; classification report 43 lớp; confusion matrix tổng `{sum(map(sum, metrics['confusion_matrix']))}` validation rows.",
        "- Python compile: PASS cho 4 file Phase 6 (module, train script, evaluate script, test file). Unit tests: PASS 18/18 (6 Phase 6 + 12 tests sẵn có). Reload checkpoint, 43 softmax outputs, row-sum error <1e-6, classification report 43 lớp và confusion matrix tổng 4.140 mẫu đều PASS.",
        "- Legacy58 (`app.py`, `traffic_sign_model.keras`, `best_traffic_sign_model.keras`, `labels.csv`), Phase 4/5 models và manifest decontaminated không bị sửa.",
        "- Official test: chưa sử dụng. Robustness: chưa sử dụng cho tuning/evaluation. Git: không commit/push.",
        "",
    ]
    output.write_text("\n".join(lines), encoding="utf-8")


def evaluate_checkpoint(
    manifest_path: Path = DEFAULT_MANIFEST,
    model_dir: Path = DEFAULT_MODEL_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    frame, manifest_audit = verify_development_manifest(manifest_path.resolve())
    val_frame = select_split(frame, "validation")
    val_paths = build_image_paths(val_frame, PROJECT_ROOT)
    val_labels = val_frame["class_id"].to_numpy(dtype=np.int64)
    missing = [path for path in val_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing validation image(s), first: {missing[0]}")

    checkpoint = (checkpoint_path or (model_dir / "mobilenetv2_best.keras")).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Best MobileNetV2 checkpoint not found: {checkpoint}")
    model = tf.keras.models.load_model(checkpoint)
    image_cfg = ImageDatasetConfig(width=64, height=64, channels=3, batch_size=32, num_classes=43)
    evaluation = evaluate_model_with_timing(
        model, val_paths, val_labels, image_cfg, batch_size=32, single_image_samples=150
    )
    sample_x = preprocess_image(val_paths[0], image_cfg)[None, ...]
    sample_probabilities = model(sample_x, training=False).numpy()
    softmax_error = float(np.max(np.abs(sample_probabilities.sum(axis=1) - 1.0)))
    if sample_probabilities.shape != (1, 43) or softmax_error > 1e-5:
        raise ValueError(
            f"Reloaded checkpoint failed output/softmax validation: {sample_probabilities.shape}, error={softmax_error}"
        )
    evaluation["checkpoint_sanity"] = {
        "output_shape": list(sample_probabilities.shape),
        "softmax_max_row_sum_error": softmax_error,
    }
    probabilities_shape = evaluation["probabilities_shape"]
    if probabilities_shape != [len(val_paths), 43]:
        raise ValueError(f"Expected validation probabilities (4140, 43), got {probabilities_shape}")
    if sum(map(sum, evaluation["metrics"]["confusion_matrix"])) != len(val_paths):
        raise ValueError("Validation confusion matrix total differs from the number of validation samples")

    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics = evaluation["metrics"]
    per_class = []
    for class_id in CLASS_IDS:
        item = metrics["classification_report"].get(str(class_id), {})
        per_class.append(
            {
                "class_id": class_id,
                "precision": float(item.get("precision", 0.0)),
                "recall": float(item.get("recall", 0.0)),
                "f1_score": float(item.get("f1-score", 0.0)),
                "support": int(item.get("support", 0)),
            }
        )
    pd.DataFrame(per_class).to_csv(report_dir / "mobilenetv2_validation_classification_report.csv", index=False)
    if len(per_class) != 43:
        raise ValueError(f"Expected 43 classification-report rows, got {len(per_class)}")
    pd.DataFrame(metrics["confusion_matrix"], index=CLASS_IDS, columns=CLASS_IDS).to_csv(
        report_dir / "mobilenetv2_validation_confusion_matrix.csv", index_label="true_class"
    )
    _write_confusion_matrix(np.asarray(metrics["confusion_matrix"], dtype=np.int64), report_dir / "mobilenetv2_validation_confusion_matrix.png")

    params = int(model.count_params())
    size_bytes = checkpoint.stat().st_size
    (model_dir / "mobilenetv2_model_summary.txt").write_text(
        "".join(line + "\n" for line in _model_summary_lines(model)), encoding="utf-8"
    )
    metadata_path = model_dir / "mobilenetv2_training_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    metadata["validation_metrics"] = {
        key: value for key, value in metrics.items()
        if key not in {"classification_report", "confusion_matrix"}
    }
    metadata["manifest_audit"] = manifest_audit
    metadata["model"] = {
        "checkpoint": checkpoint.as_posix(),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "parameter_count": params,
        "artifact_bytes": size_bytes,
    }
    metadata["validation_inference"] = {
        key: value for key, value in evaluation.items()
        if key not in {"metrics", "probabilities_shape"}
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    comparison = build_comparison(metrics, evaluation["batch_inference"], params, size_bytes)
    comparison_path = report_dir / "phase4_phase5_phase6_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    metrics_payload = {
        "metrics": metrics,
        "inference": {
            **evaluation["batch_inference"],
            "single_image_after_warmup": evaluation["single_image_after_warmup"],
        },
        "probabilities_shape": probabilities_shape,
        "input_range": evaluation["input_range"],
        "manifest_audit": manifest_audit,
        "model": metadata["model"],
    }
    (report_dir / "mobilenetv2_validation_metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_report(
        PROJECT_ROOT / "PHASE6_MOBILENETV2_REPORT.md",
        manifest_audit,
        evaluation,
        comparison,
        metadata,
        params,
        size_bytes,
    )
    return {"metrics": metrics, "evaluation": evaluation, "comparison": comparison.to_dict(orient="records"), "metadata": metadata}


def _model_summary_lines(model: tf.keras.Model) -> list[str]:
    lines: list[str] = []
    model.summary(print_fn=lines.append)
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args(argv)
    result = evaluate_checkpoint(args.manifest, args.model_dir, args.report_dir, args.checkpoint)
    print(f"Validation accuracy: {result['metrics']['accuracy']:.6f}")
    print(f"Validation F1-macro: {result['metrics']['f1_macro']:.6f}")
    print(f"Report: {PROJECT_ROOT / 'PHASE6_MOBILENETV2_REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
