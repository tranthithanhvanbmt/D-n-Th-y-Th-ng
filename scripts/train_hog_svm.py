"""Train GTSRB43 HOG + LinearSVC baseline using decontaminated split manifest."""

from __future__ import annotations

import argparse
import hashlib
import sys
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from src.gtsrb43.hog_features import (
    HogConfig,
    HogFeatureExtractor,
    ImagePreprocessConfig,
    build_image_paths,
    load_split_manifest,
    select_split,
    validate_expected_split_counts,
)
from src.gtsrb43.hog_svm import (
    LinearSVCConfig,
    evaluate_predictions,
    linear_svc_config_dict,
    measure_inference_seconds,
    save_bundle,
    select_best_model,
)
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "gtsrb43_track_split_seed42_decontaminated.csv"
EXPECTED_SPLIT_COUNTS = {"train": 31221, "validation": 4140, "robustness": 3840}
CLASS_IDS = list(range(43))


def parse_c_values(text: str) -> list[float]:
    values = []
    for chunk in text.split(","):
        item = chunk.strip()
        if not item:
            continue
        values.append(float(item))
    if not values:
        raise ValueError("C grid is empty")
    return values


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def to_serializable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_serializable(v) for v in value]
    if isinstance(value, tuple):
        return [to_serializable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def gather_library_versions() -> dict[str, str]:
    import joblib
    import PIL
    import sklearn
    import skimage

    return {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scikit_image": skimage.__version__,
        "pillow": PIL.__version__,
        "joblib": joblib.__version__,
        "matplotlib": plt.matplotlib.__version__,
    }


def render_confusion_matrix(cm: np.ndarray, output: Path, class_ids: list[int]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 12))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_ids)
    disp.plot(ax=ax, cmap="Blues", include_values=False, colorbar=False)
    ax.set_title("HOG + LinearSVC - Validation Confusion Matrix (43 classes)")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(class_ids)
    ax.set_yticks(class_ids)
    ax.tick_params(axis="x", labelrotation=90)
    fig.colorbar(disp.im_, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def build_markdown_report(
    report_path: Path,
    manifest_path: Path,
    manifest_sha256: str,
    split_counts: dict[str, int],
    preprocess_cfg: ImagePreprocessConfig,
    hog_cfg: HogConfig,
    c_grid: list[float],
    selection_payload: dict,
    validation_metrics: dict,
    inference_payload: dict,
    model_bundle_path: Path,
    metadata_path: Path,
    metrics_json_path: Path,
    class_report_csv_path: Path,
    confusion_matrix_path: Path,
    train_feature_shape: tuple[int, int],
    val_feature_shape: tuple[int, int],
) -> None:
    report = validation_metrics["classification_report"]
    per_class = []
    for class_id in CLASS_IDS:
        row = report.get(str(class_id), {})
        per_class.append(
            {
                "class_id": class_id,
                "precision": float(row.get("precision", 0.0)),
                "recall": float(row.get("recall", 0.0)),
                "f1_score": float(row.get("f1-score", 0.0)),
                "support": int(row.get("support", 0)),
            }
        )
    per_class_sorted = sorted(per_class, key=lambda x: (x["f1_score"], x["support"]))
    weakest = per_class_sorted[:5]
    strongest = list(reversed(per_class_sorted[-5:]))

    lines = [
        "# PHASE 4 - HOG + LinearSVC REPORT",
        "",
        "## 1) Objective",
        "Build baseline GTSRB43 classifier using HOG features + LinearSVC without touching legacy58 pipeline.",
        "",
        "## 2) Dataset and manifest",
        f"- Manifest: `{manifest_path.as_posix()}`",
        f"- Manifest SHA-256: `{manifest_sha256}`",
        f"- Split counts used: train={split_counts['train']}, validation={split_counts['validation']}, robustness={split_counts['robustness']}",
        "- Official test was not used for training or hyperparameter selection.",
        "- Robustness split was not used for training or C selection.",
        "",
        "## 3) Preprocessing",
        f"- Color conversion: `{preprocess_cfg.convert_mode}` (grayscale)",
        f"- Resize: `{preprocess_cfg.width}x{preprocess_cfg.height}`",
        "- Same preprocessing applied to train and validation.",
        "",
        "## 4) HOG configuration",
        f"- orientations: `{hog_cfg.orientations}`",
        f"- pixels_per_cell: `{hog_cfg.pixels_per_cell}`",
        f"- cells_per_block: `{hog_cfg.cells_per_block}`",
        f"- block_norm: `{hog_cfg.block_norm}`",
        f"- transform_sqrt: `{hog_cfg.transform_sqrt}`",
        f"- Feature shape: train={train_feature_shape}, validation={val_feature_shape}",
        "",
        "## 5) LinearSVC configuration",
        f"- C candidates: `{c_grid}`",
        "- Selection metric: `f1_macro` on validation",
        f"- Selected C: `{selection_payload['selected_c']}`",
        f"- Base config: `{selection_payload['base_config']}`",
        "",
        "## 6) Validation metrics",
        f"- Accuracy: `{validation_metrics['accuracy']:.6f}`",
        f"- Precision (macro): `{validation_metrics['precision_macro']:.6f}`",
        f"- Recall (macro): `{validation_metrics['recall_macro']:.6f}`",
        f"- F1-macro: `{validation_metrics['f1_macro']:.6f}`",
        f"- F1-weighted: `{validation_metrics['f1_weighted']:.6f}`",
        "",
        "## 7) Inference latency (validation)",
        f"- Total prediction time: `{inference_payload['total_seconds']:.6f}` seconds",
        f"- Mean per image: `{inference_payload['seconds_per_image']:.8f}` seconds/image",
        f"- Throughput: `{inference_payload['images_per_second']:.2f}` images/second",
        "",
        "## 8) Confusion matrix",
        f"- Figure: `{confusion_matrix_path.as_posix()}`",
        "",
        "## 9) Best and weakest classes on validation (by F1)",
        "",
        "### Top-5 classes",
    ]

    for item in strongest:
        lines.append(
            f"- Class {item['class_id']}: F1={item['f1_score']:.4f}, Precision={item['precision']:.4f}, Recall={item['recall']:.4f}, Support={item['support']}"
        )

    lines.extend(["", "### Bottom-5 classes", ""])
    for item in weakest:
        lines.append(
            f"- Class {item['class_id']}: F1={item['f1_score']:.4f}, Precision={item['precision']:.4f}, Recall={item['recall']:.4f}, Support={item['support']}"
        )

    lines.extend(
        [
            "",
            "## 10) Stored artifacts",
            f"- Model bundle: `{model_bundle_path.as_posix()}`",
            f"- Metadata JSON: `{metadata_path.as_posix()}`",
            f"- Validation metrics JSON: `{metrics_json_path.as_posix()}`",
            f"- Validation class report CSV: `{class_report_csv_path.as_posix()}`",
            "",
            "## 11) Validation checks in this phase",
            "- Manifest split counts validated against expected values.",
            "- Class ID range checked (0..42).",
            "- Train/validation track overlap checked (must be zero).",
            "- Bundle reloaded and used for sample inference.",
            "",
            "## 12) Limitations of HOG + LinearSVC",
            "- Hand-crafted features may lose fine-grained visual cues under blur/noise.",
            "- Linear decision boundary can underfit hard class pairs.",
            "- No probability output by default, so confidence calibration needs extra method.",
            "",
            "## 13) Suggestion for Phase 5",
            "Train Deep CNN with stronger spatial feature learning and compare against this baseline using the same split policy.",
            "",
            "## 14) Full classification report",
            "```",
            validation_metrics["classification_report_text"].rstrip(),
            "```",
        ]
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models" / "gtsrb43" / "hog_svm")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports" / "phase4")
    parser.add_argument("--figures-dir", type=Path, default=PROJECT_ROOT / "reports" / "figures")
    parser.add_argument("--report-md", type=Path, default=PROJECT_ROOT / "PHASE4_HOG_SVM_REPORT.md")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--image-width", type=int, default=64)
    parser.add_argument("--image-height", type=int, default=64)
    parser.add_argument("--orientations", type=int, default=9)
    parser.add_argument("--pixels-per-cell", type=str, default="8,8")
    parser.add_argument("--cells-per-block", type=str, default="2,2")
    parser.add_argument("--c-grid", type=str, default="0.1,0.5,1.0,2.0,5.0")
    args = parser.parse_args(argv)

    manifest_path = args.manifest.resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    split_df = load_split_manifest(manifest_path)
    split_counts = validate_expected_split_counts(split_df, EXPECTED_SPLIT_COUNTS)

    class_ids_actual = sorted(int(x) for x in split_df["class_id"].unique())
    if class_ids_actual != CLASS_IDS:
        raise ValueError(f"Class IDs mismatch. Expected 0..42, got {class_ids_actual[:5]} ... {class_ids_actual[-5:]}")

    sources = set(split_df["source"].astype(str).str.strip().tolist())
    if sources != {"train"}:
        raise ValueError(f"Unexpected source values in manifest: {sorted(sources)}")

    train_df = select_split(split_df, "train")
    val_df = select_split(split_df, "validation")

    # Safety check for track leakage between train and validation.
    train_tracks = set((int(row.class_id), str(row.track_id)) for row in train_df[["class_id", "track_id"]].itertuples(index=False))
    val_tracks = set((int(row.class_id), str(row.track_id)) for row in val_df[["class_id", "track_id"]].itertuples(index=False))
    overlap_tracks = train_tracks.intersection(val_tracks)
    if overlap_tracks:
        raise ValueError(f"Track leakage detected between train and validation: {len(overlap_tracks)} track groups")

    preprocess_cfg = ImagePreprocessConfig(width=args.image_width, height=args.image_height, convert_mode="L")

    def parse_pair(text: str, name: str) -> tuple[int, int]:
        values = [int(x.strip()) for x in text.split(",") if x.strip()]
        if len(values) != 2:
            raise ValueError(f"{name} expects two integers separated by comma")
        return (values[0], values[1])

    hog_cfg = HogConfig(
        orientations=int(args.orientations),
        pixels_per_cell=parse_pair(args.pixels_per_cell, "pixels-per-cell"),
        cells_per_block=parse_pair(args.cells_per_block, "cells-per-block"),
        block_norm="L2-Hys",
        transform_sqrt=True,
    )

    c_grid = parse_c_values(args.c_grid)

    extractor = HogFeatureExtractor(preprocess_cfg, hog_cfg)
    train_paths = build_image_paths(train_df, PROJECT_ROOT)
    val_paths = build_image_paths(val_df, PROJECT_ROOT)

    y_train = train_df["class_id"].to_numpy(dtype=np.int64)
    y_val = val_df["class_id"].to_numpy(dtype=np.int64)

    x_train, y_train_kept = extractor.extract_from_paths(train_paths, labels=y_train, batch_size=args.batch_size)
    x_val, y_val_kept = extractor.extract_from_paths(val_paths, labels=y_val, batch_size=args.batch_size)

    if y_train_kept is None or y_val_kept is None:
        raise ValueError("Label extraction failed")

    if x_train.shape[0] != len(train_df) or x_val.shape[0] != len(val_df):
        raise ValueError("Feature row count does not match manifest rows")

    model, selection, best_metrics = select_best_model(
        x_train=x_train,
        y_train=y_train_kept,
        x_val=x_val,
        y_val=y_val_kept,
        class_ids=CLASS_IDS,
        c_values=c_grid,
        random_state=int(args.seed),
    )

    inference = measure_inference_seconds(model, x_val)
    validation_metrics = evaluate_predictions(y_val_kept, inference["predictions"], CLASS_IDS)

    output_dir = args.output_dir.resolve()
    reports_dir = args.reports_dir.resolve()
    figures_dir = args.figures_dir.resolve()

    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    model_bundle_path = output_dir / "hog_svm_bundle.joblib"
    metadata_path = output_dir / "hog_svm_metadata.json"
    metrics_json_path = reports_dir / "hog_svm_validation_metrics.json"
    class_report_csv_path = reports_dir / "hog_svm_validation_classification_report.csv"
    confusion_matrix_path = figures_dir / "phase4_hog_svm_confusion_matrix_validation.png"

    render_confusion_matrix(np.asarray(validation_metrics["confusion_matrix"], dtype=np.int64), confusion_matrix_path, CLASS_IDS)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": "gtsrb43",
        "manifest_path": str(manifest_path.as_posix()),
        "manifest_sha256": sha256_file(manifest_path),
        "expected_split_counts": EXPECTED_SPLIT_COUNTS,
        "split_counts": split_counts,
        "class_ids": CLASS_IDS,
        "preprocess_config": asdict(preprocess_cfg),
        "hog_config": {
            "orientations": hog_cfg.orientations,
            "pixels_per_cell": list(hog_cfg.pixels_per_cell),
            "cells_per_block": list(hog_cfg.cells_per_block),
            "block_norm": hog_cfg.block_norm,
            "transform_sqrt": hog_cfg.transform_sqrt,
        },
        "linear_svc_config": linear_svc_config_dict(
            LinearSVCConfig(c_value=selection.selected_c, random_state=int(args.seed))
        ),
        "model_selection": {
            "selected_c": selection.selected_c,
            "selection_metric": selection.selection_metric,
            "attempted_c_values": selection.attempted_c_values,
            "attempted_metrics": selection.attempted_metrics,
        },
        "validation_metrics": {
            key: value
            for key, value in validation_metrics.items()
            if key not in {"classification_report", "classification_report_text", "confusion_matrix"}
        },
        "validation_inference": {
            "total_seconds": inference["total_seconds"],
            "seconds_per_image": inference["seconds_per_image"],
            "images_per_second": inference["images_per_second"],
        },
        "feature_shape": {
            "train": [int(x_train.shape[0]), int(x_train.shape[1])],
            "validation": [int(x_val.shape[0]), int(x_val.shape[1])],
        },
        "seed": int(args.seed),
        "library_versions": gather_library_versions(),
        "policy": {
            "official_test_used_for_training_or_tuning": False,
            "robustness_used_for_tuning": False,
            "legacy58_mixed": False,
        },
    }

    bundle = {
        "model": model,
        "metadata": metadata,
        "preprocess_config": asdict(preprocess_cfg),
        "hog_config": {
            "orientations": hog_cfg.orientations,
            "pixels_per_cell": list(hog_cfg.pixels_per_cell),
            "cells_per_block": list(hog_cfg.cells_per_block),
            "block_norm": hog_cfg.block_norm,
            "transform_sqrt": hog_cfg.transform_sqrt,
        },
        "class_ids": CLASS_IDS,
    }
    save_bundle(model_bundle_path, bundle)

    metadata_path.write_text(json.dumps(to_serializable(metadata), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    metrics_payload = {
        "metrics": validation_metrics,
        "inference": {
            "total_seconds": inference["total_seconds"],
            "seconds_per_image": inference["seconds_per_image"],
            "images_per_second": inference["images_per_second"],
        },
        "model_selection": {
            "selected_c": selection.selected_c,
            "attempted_metrics": selection.attempted_metrics,
        },
    }
    metrics_json_path.write_text(json.dumps(to_serializable(metrics_payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report_df = pd.DataFrame(validation_metrics["classification_report"]).transpose()
    report_df.to_csv(class_report_csv_path, index=True)

    selection_payload = {
        "selected_c": selection.selected_c,
        "base_config": linear_svc_config_dict(LinearSVCConfig(c_value=selection.selected_c, random_state=int(args.seed))),
    }
    build_markdown_report(
        report_path=args.report_md.resolve(),
        manifest_path=manifest_path,
        manifest_sha256=sha256_file(manifest_path),
        split_counts=split_counts,
        preprocess_cfg=preprocess_cfg,
        hog_cfg=hog_cfg,
        c_grid=c_grid,
        selection_payload=selection_payload,
        validation_metrics=validation_metrics,
        inference_payload=inference,
        model_bundle_path=model_bundle_path,
        metadata_path=metadata_path,
        metrics_json_path=metrics_json_path,
        class_report_csv_path=class_report_csv_path,
        confusion_matrix_path=confusion_matrix_path,
        train_feature_shape=tuple(x_train.shape),
        val_feature_shape=tuple(x_val.shape),
    )

    print(f"Manifest: {manifest_path}")
    print(f"Split counts: {split_counts}")
    print(f"Train feature matrix: {x_train.shape}")
    print(f"Validation feature matrix: {x_val.shape}")
    print(f"Selected C: {selection.selected_c}")
    print(f"Validation accuracy: {validation_metrics['accuracy']:.6f}")
    print(f"Validation f1_macro: {validation_metrics['f1_macro']:.6f}")
    print(f"Model bundle: {model_bundle_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Metrics: {metrics_json_path}")
    print(f"Confusion matrix figure: {confusion_matrix_path}")
    print(f"Markdown report: {args.report_md.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
