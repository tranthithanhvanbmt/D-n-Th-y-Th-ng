"""Run Phase 10 Final Evaluation on the locked GTSRB43 Official Test set (12,630 images)."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from src.gtsrb43.official_test_evaluation import (
    evaluate_model_on_official_test,
    verify_official_test_dataset,
)
from src.gtsrb43.robustness_evaluation import CLASS_IDS, to_serializable


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "phase10_final"
MODEL_ORDER = ("hog_svm", "deep_cnn", "mobilenetv2")
MODEL_DISPLAY = {
    "hog_svm": "HOG + LinearSVC (Phase 4)",
    "deep_cnn": "Deep CNN (Phase 5)",
    "mobilenetv2": "MobileNetV2 (Phase 6 — Experimental)",
}
MODEL_SHORT = {
    "hog_svm": "HOG + LinearSVC",
    "deep_cnn": "Deep CNN",
    "mobilenetv2": "MobileNetV2 (Exp.)",
}
MODEL_COLORS = {
    "hog_svm": "#1f77b4",
    "deep_cnn": "#2ca02c",
    "mobilenetv2": "#d62728",
}


def _hardware_info() -> dict[str, Any]:
    ram_total_gb: float | None = None
    ram_avail_gb: float | None = None
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            ram_total_gb = float(status.ullTotalPhys / (1024**3))
            ram_avail_gb = float(status.ullAvailPhys / (1024**3))
    except Exception:
        pass

    import joblib
    import PIL
    import skimage
    import sklearn

    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "ram_total_gb": ram_total_gb,
        "ram_available_gb": ram_avail_gb,
        "tensorflow_gpu_devices": [str(d) for d in tf.config.list_physical_devices("GPU")],
        "library_versions": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scikit_image": skimage.__version__,
            "pillow": PIL.__version__,
            "joblib": joblib.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }


def _save_confusion_matrix_png(cm: np.ndarray, title: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Predicted class_id")
    ax.set_ylabel("True class_id")
    ax.set_xticks(CLASS_IDS)
    ax.set_yticks(CLASS_IDS)
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _load_prior_split_benchmarks() -> dict[str, dict[str, dict[str, float]]]:
    """Read frozen Validation (Phase 4-6) and Robustness (Phase 8) numbers without modifying them."""

    p4 = json.loads((PROJECT_ROOT / "reports" / "phase4" / "hog_svm_validation_metrics.json").read_text(encoding="utf-8"))["metrics"]
    p5 = json.loads((PROJECT_ROOT / "reports" / "phase5" / "deep_cnn_validation_metrics.json").read_text(encoding="utf-8"))["metrics"]
    p6 = json.loads((PROJECT_ROOT / "reports" / "phase6" / "mobilenetv2_validation_metrics.json").read_text(encoding="utf-8"))["metrics"]
    p8_df = pd.read_csv(PROJECT_ROOT / "reports" / "phase8_robustness" / "robustness_summary_comparison.csv")

    val_map = {"hog_svm": p4, "deep_cnn": p5, "mobilenetv2": p6}
    out: dict[str, dict[str, dict[str, float]]] = {}
    for mid in MODEL_ORDER:
        v = val_map[mid]
        r_clean = p8_df[(p8_df["model_id"] == mid) & (p8_df["condition_id"] == "clean")].iloc[0]
        r_deg = p8_df[(p8_df["model_id"] == mid) & (p8_df["condition_id"] != "clean")]
        out[mid] = {
            "validation": {
                "samples": 4140,
                "accuracy": float(v["accuracy"]),
                "precision_macro": float(v["precision_macro"]),
                "recall_macro": float(v["recall_macro"]),
                "f1_macro": float(v["f1_macro"]),
                "f1_weighted": float(v["f1_weighted"]),
            },
            "robustness_clean": {
                "samples": 3840,
                "accuracy": float(r_clean["accuracy"]),
                "precision_macro": float(r_clean["precision_macro"]),
                "recall_macro": float(r_clean["recall_macro"]),
                "f1_macro": float(r_clean["f1_macro"]),
                "f1_weighted": float(r_clean["f1_weighted"]),
            },
            "robustness_degraded_mean_12": {
                "samples": 3840,
                "accuracy": float(r_deg["accuracy"].mean()),
                "precision_macro": float(r_deg["precision_macro"].mean()),
                "recall_macro": float(r_deg["recall_macro"].mean()),
                "f1_macro": float(r_deg["f1_macro"].mean()),
                "f1_weighted": float(r_deg["f1_weighted"].mean()),
            },
        }
    return out


def _plot_cross_split_comparison(comparison_df: pd.DataFrame, output_path: Path) -> None:
    splits = [
        ("validation", "Validation\n(n=4,140)"),
        ("robustness_clean", "Robustness Clean\n(n=3,840)"),
        ("robustness_degraded_mean_12", "Robustness Mean\n(12 Degradations)"),
        ("official_test", "Official Test\n(n=12,630)"),
    ]
    xs = np.arange(len(splits))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for ax, metric_col, title in (
        (axes[0], "accuracy", "Accuracy across Isolated Evaluation Sets"),
        (axes[1], "f1_macro", "F1-macro across Isolated Evaluation Sets"),
    ):
        for idx, mid in enumerate(MODEL_ORDER):
            sub = comparison_df[comparison_df["model_id"] == mid].set_index("evaluation_set")
            vals = [float(sub.loc[s_id, metric_col]) for s_id, _ in splits]
            offset = (idx - 1) * width
            bars = ax.bar(xs + offset, vals, width=width * 0.92, label=MODEL_SHORT[mid], color=MODEL_COLORS[mid])
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(xs)
        ax.set_xticklabels([label for _, label in splits], fontsize=9)
        ax.set_ylim(0.0, 1.09)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("DT10 GTSRB43 — Separate Split Comparison (Validation vs Robustness vs Official Test)", fontsize=13, y=1.05)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--hog-batch-size", type=int, default=128)
    parser.add_argument("--cnn-batch-size", type=int, default=64)
    parser.add_argument("--mobilenet-batch-size", type=int, default=32)
    parser.add_argument("--single-latency-samples", type=int, default=150)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("1) Verifying Official Test dataset (12,630 images, 43 classes, 0 overlap)...", flush=True)
    _, test_paths, test_labels, test_audit = verify_official_test_dataset(PROJECT_ROOT)
    print(
        f"   Official Test OK: images={test_audit['official_test_images_count']}, "
        f"classes={test_audit['official_test_classes_count']}, "
        f"sha256_overlap={test_audit['sha256_overlap_with_decontaminated_dev']}, "
        f"path_overlap={test_audit['path_overlap_with_decontaminated_dev']}",
        flush=True,
    )

    hardware = _hardware_info()
    prior_benchmarks = _load_prior_split_benchmarks()
    batch_sizes = {
        "hog_svm": int(args.hog_batch_size),
        "deep_cnn": int(args.cnn_batch_size),
        "mobilenetv2": int(args.mobilenet_batch_size),
    }

    official_results: dict[str, Any] = {}
    latency_models: dict[str, Any] = {}
    comparison_rows: list[dict[str, Any]] = []

    for model_id in MODEL_ORDER:
        print(f"\n2) Evaluating {MODEL_DISPLAY[model_id]} on Official Test (n=12,630)...", flush=True)
        res = evaluate_model_on_official_test(
            project_root=PROJECT_ROOT,
            model_id=model_id,
            test_paths=test_paths,
            test_labels=test_labels,
            batch_size=batch_sizes[model_id],
            single_latency_samples=int(args.single_latency_samples),
            warmup_runs=5,
        )
        official_results[model_id] = res
        m = res["metrics"]
        bl = res["batch_latency"]
        sl = res["single_image_latency"]
        print(
            f"   [{model_id:11s}] acc={m['accuracy']:.6f} | "
            f"prec_m={m['precision_macro']:.6f} prec_w={m['precision_weighted']:.6f} | "
            f"rec_m={m['recall_macro']:.6f} rec_w={m['recall_weighted']:.6f} | "
            f"f1_m={m['f1_macro']:.6f} f1_w={m['f1_weighted']:.6f} | "
            f"({m['correct_count']}/{m['total_count']}, err={m['error_count']})",
            flush=True,
        )
        print(
            f"   Latency: load={res['model_load_seconds']:.3f}s | "
            f"batch(bs={bl['batch_size']}) pre={bl['preprocessing_total_seconds']:.2f}s "
            f"inf={bl['inference_total_seconds']:.2f}s e2e={bl['end_to_end_total_seconds']:.2f}s ({bl['end_to_end_images_per_second']:.1f} img/s) | "
            f"single_med(ms) pre={sl['preprocessing_median_seconds']*1000:.2f} "
            f"inf={sl['inference_median_seconds']*1000:.2f} e2e={sl['end_to_end_median_seconds']*1000:.2f}",
            flush=True,
        )

        # Save FINAL_CLASSIFICATION_REPORT_<model>.csv
        cr_rows = [
            {
                "class_id": k,
                "precision": m["per_class"][k]["precision"],
                "recall": m["per_class"][k]["recall"],
                "f1_score": m["per_class"][k]["f1_score"],
                "support": m["per_class"][k]["support"],
            }
            for k in CLASS_IDS
        ]
        pd.DataFrame(cr_rows).to_csv(output_dir / f"FINAL_CLASSIFICATION_REPORT_{model_id}.csv", index=False)

        # Save FINAL_CONFUSION_MATRIX_<model>.csv and .png
        cm_arr = np.asarray(m["confusion_matrix"], dtype=np.int64)
        pd.DataFrame(cm_arr, index=CLASS_IDS, columns=CLASS_IDS).to_csv(
            output_dir / f"FINAL_CONFUSION_MATRIX_{model_id}.csv", index_label="true_class"
        )
        _save_confusion_matrix_png(
            cm_arr,
            title=(
                f"{MODEL_DISPLAY[model_id]} — Official Test Confusion Matrix (n=12,630)\n"
                f"Accuracy={m['accuracy']:.4f} | F1-macro={m['f1_macro']:.4f} | F1-weighted={m['f1_weighted']:.4f}"
            ),
            output_path=output_dir / f"FINAL_CONFUSION_MATRIX_{model_id}.png",
        )

        # Add separated cross-split rows (never merged!)
        for split_key, split_label in (
            ("validation", "Validation (Phase 4-6)"),
            ("robustness_clean", "Robustness Clean (Phase 8)"),
            ("robustness_degraded_mean_12", "Robustness Mean 12 Degradations (Phase 8)"),
        ):
            prior = prior_benchmarks[model_id][split_key]
            comparison_rows.append(
                {
                    "model_id": model_id,
                    "model_name": MODEL_DISPLAY[model_id],
                    "score_type": res["score_type"],
                    "evaluation_set": split_key,
                    "evaluation_set_label": split_label,
                    "samples": int(prior["samples"]),
                    "accuracy": prior["accuracy"],
                    "precision_macro": prior["precision_macro"],
                    "precision_weighted": np.nan,
                    "recall_macro": prior["recall_macro"],
                    "recall_weighted": np.nan,
                    "f1_macro": prior["f1_macro"],
                    "f1_weighted": prior["f1_weighted"],
                    "correct_count": np.nan,
                    "error_count": np.nan,
                    "batch_end_to_end_seconds": np.nan,
                    "batch_end_to_end_images_per_sec": np.nan,
                    "single_end_to_end_median_ms": np.nan,
                }
            )

        comparison_rows.append(
            {
                "model_id": model_id,
                "model_name": MODEL_DISPLAY[model_id],
                "score_type": res["score_type"],
                "evaluation_set": "official_test",
                "evaluation_set_label": "Official Test (Phase 10)",
                "samples": int(m["total_count"]),
                "accuracy": m["accuracy"],
                "precision_macro": m["precision_macro"],
                "precision_weighted": m["precision_weighted"],
                "recall_macro": m["recall_macro"],
                "recall_weighted": m["recall_weighted"],
                "f1_macro": m["f1_macro"],
                "f1_weighted": m["f1_weighted"],
                "correct_count": int(m["correct_count"]),
                "error_count": int(m["error_count"]),
                "batch_end_to_end_seconds": bl["end_to_end_total_seconds"],
                "batch_end_to_end_images_per_sec": bl["end_to_end_images_per_second"],
                "single_end_to_end_median_ms": sl["end_to_end_median_seconds"] * 1000.0,
            }
        )

        latency_models[model_id] = {
            "display_name": MODEL_DISPLAY[model_id],
            "checkpoint_path": res["checkpoint_path"],
            "checkpoint_sha256": res["checkpoint_sha256"],
            "checkpoint_bytes": res["checkpoint_bytes"],
            "model_load_seconds": res["model_load_seconds"],
            "batch_official_test": bl,
            "single_image_after_warmup": sl,
        }

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(output_dir / "FINAL_MODEL_COMPARISON.csv", index=False)
    _plot_cross_split_comparison(comparison_df, output_dir / "FINAL_CROSS_SPLIT_COMPARISON.png")

    metrics_payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 10 — Final Official Test Evaluation & Handover",
        "policy": {
            "official_test_used_only_in_phase10": True,
            "retraining_or_tuning_on_official_test": False,
            "checkpoints_modified": False,
            "manifest_modified": False,
            "legacy58_modified": False,
            "augmentation_disabled": True,
            "horizontal_flip_used": False,
            "roi_ground_truth_crop_used": False,
            "hog_svm_fake_confidence_shown": False,
        },
        "caveats": [
            "Phase 5.1 caveat: Deep CNN checkpoints retain RandomContrast.value_range=(0,255) during training while inputs were scaled to [0,1]; inference disables augmentation (training=False).",
            "Phase 6 caveat: MobileNetV2 achieved low accuracy and remains labeled strictly as an experimental model.",
            "Phase 8 caveat: Synthetic robustness degradations do not replace real-world road photography.",
            "Phase 9 caveat: Vietnam traffic law mapping is for academic reference only, not legal advice or automated enforcement; Law 118/2025/QH15 authority transfer is recorded as verified on 2026-12-19.",
        ],
        "official_test_audit": test_audit,
        "hardware": hardware,
        "prior_benchmarks_separate": prior_benchmarks,
        "official_test_results": official_results,
    }
    (output_dir / "FINAL_OFFICIAL_TEST_METRICS.json").write_text(
        json.dumps(to_serializable(metrics_payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    latency_report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware,
        "timing_protocol": {
            "model_load_timed_separately": True,
            "warmup_excluded_from_inference_timing": True,
            "batch_includes_disk_read_and_preprocessing_separately": True,
            "single_image_samples": int(args.single_latency_samples),
            "single_image_warmup_runs": 5,
            "device": "CPU-only (TensorFlow GPU devices: [])",
        },
        "models": latency_models,
    }
    (output_dir / "FINAL_LATENCY_REPORT.json").write_text(
        json.dumps(to_serializable(latency_report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\nPhase 10 final artifacts saved under: {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
