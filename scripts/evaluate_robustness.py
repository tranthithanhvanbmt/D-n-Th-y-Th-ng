"""Run Phase 8 Robustness Evaluation for the three GTSRB43 models (DT10).

Evaluates HOG + LinearSVC, Deep CNN, and MobileNetV2 exclusively on the 3,840-image
``robustness`` split from ``gtsrb43_track_split_seed42_decontaminated.csv`` across
clean, Gaussian blur, low light, Gaussian noise, and combined degradations.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import sys
from dataclasses import asdict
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

from src.gtsrb43.robustness_evaluation import (
    CLASS_IDS,
    CONDITION_BY_ID,
    CONDITION_SPECS,
    DegradationCondition,
    compute_degradation_deltas,
    evaluate_hog_svm_condition,
    evaluate_keras_condition,
    load_hog_svm_runtime,
    load_keras_runtime,
    measure_single_image_latency,
    to_serializable,
    verify_robustness_manifest,
)


DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "gtsrb43_track_split_seed42_decontaminated.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "phase8_robustness"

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
KEY_CONFUSION_CONDITIONS = (
    "clean",
    "blur_heavy",
    "low_light_heavy",
    "noise_heavy",
    "combo_blur_low_light",
    "combo_low_light_noise",
    "combo_blur_noise",
)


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


def _plot_severity_curves(
    summary_df: pd.DataFrame,
    metric_col: str,
    ylabel: str,
    title_prefix: str,
    output_path: Path,
    models: Sequence[str],
) -> None:
    families = [
        ("blur", "Gaussian Blur", ["clean", "blur_mild", "blur_medium", "blur_heavy"], ["Clean", "Mild\n(k=3, σ=0.8)", "Medium\n(k=5, σ=1.5)", "Heavy\n(k=7, σ=2.5)"]),
        ("low_light", "Low Light", ["clean", "low_light_mild", "low_light_medium", "low_light_heavy"], ["Clean", "Mild\n(×0.70)", "Medium\n(×0.45)", "Heavy\n(×0.25)"]),
        ("noise", "Gaussian Noise", ["clean", "noise_mild", "noise_medium", "noise_heavy"], ["Clean", "Mild\n(σ=10)", "Medium\n(σ=25)", "Heavy\n(σ=45)"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True)
    for ax, (_, fam_title, cond_ids, x_labels) in zip(axes, families):
        xs = np.arange(len(cond_ids))
        for model_id in models:
            sub = summary_df[summary_df["model_id"] == model_id].set_index("condition_id")
            if not all(cid in sub.index for cid in cond_ids):
                continue
            ys = [float(sub.loc[cid, metric_col]) for cid in cond_ids]
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=2.2,
                markersize=6,
                label=MODEL_SHORT[model_id],
                color=MODEL_COLORS[model_id],
            )
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
        ax.set_title(fam_title, fontsize=11)
        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.set_ylim(-0.02, 1.08)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_xlabel("Severity Level")
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(models), frameon=True, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle(f"{title_prefix} — GTSRB43 Robustness Split (n=3,840)", fontsize=13, y=1.05)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_drop_vs_clean(summary_df: pd.DataFrame, output_path: Path, models: Sequence[str], condition_ids: Sequence[str]) -> None:
    degraded_ids = [cid for cid in condition_ids if cid != "clean"]
    if not degraded_ids:
        return
    labels = [CONDITION_BY_ID[cid].display_name for cid in degraded_ids]
    xs = np.arange(len(degraded_ids))
    width = 0.8 / max(1, len(models))

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    for ax, col, title in (
        (axes[0], "accuracy_drop_vs_clean", "Accuracy Drop vs Clean (Clean − Degraded; lower is more robust)"),
        (axes[1], "f1_macro_drop_vs_clean", "F1-macro Drop vs Clean (Clean − Degraded; lower is more robust)"),
    ):
        for idx, model_id in enumerate(models):
            sub = summary_df[summary_df["model_id"] == model_id].set_index("condition_id")
            vals = [float(sub.loc[cid, col]) for cid in degraded_ids]
            offset = (idx - (len(models) - 1) / 2.0) * width
            ax.bar(xs + offset, vals, width=width * 0.92, label=MODEL_SHORT[model_id], color=MODEL_COLORS[model_id])
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Absolute Drop")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="upper left")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_overview_heatmap(summary_df: pd.DataFrame, output_path: Path, models: Sequence[str], condition_ids: Sequence[str]) -> None:
    row_labels = [CONDITION_BY_ID[cid].display_name for cid in condition_ids]
    col_labels = [MODEL_SHORT[m] for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(14, 7.5), sharey=True)
    for ax, col, title in (
        (axes[0], "accuracy", "Accuracy (n=3,840)"),
        (axes[1], "f1_macro", "F1-macro (n=3,840)"),
    ):
        grid = np.zeros((len(condition_ids), len(models)), dtype=np.float64)
        for i, cid in enumerate(condition_ids):
            for j, mid in enumerate(models):
                row = summary_df[(summary_df["model_id"] == mid) & (summary_df["condition_id"] == cid)]
                grid[i, j] = float(row[col].iloc[0])
        im = ax.imshow(grid, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_title(title, fontsize=12)
        ax.set_xticks(np.arange(len(models)))
        ax.set_xticklabels(col_labels, fontsize=10)
        ax.set_yticks(np.arange(len(condition_ids)))
        ax.set_yticklabels(row_labels, fontsize=9)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                val = grid[i, j]
                text_color = "white" if val > 0.58 else "black"
                ax.text(j, i, f"{val:.4f}", ha="center", va="center", color=text_color, fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Phase 8 Robustness Overview Heatmap — Three GTSRB43 Models", fontsize=13)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_per_class_recall_heatmap(
    per_class_df: pd.DataFrame,
    output_path: Path,
    models: Sequence[str],
    condition_ids: Sequence[str],
) -> None:
    fig, axes = plt.subplots(len(models), 1, figsize=(18, 4.4 * len(models)), sharex=True)
    if len(models) == 1:
        axes = [axes]
    cond_labels = [CONDITION_BY_ID[cid].display_name for cid in condition_ids]

    for ax, model_id in zip(axes, models):
        sub = per_class_df[per_class_df["model_id"] == model_id]
        grid = np.zeros((len(condition_ids), 43), dtype=np.float64)
        for i, cid in enumerate(condition_ids):
            c_sub = sub[sub["condition_id"] == cid].set_index("class_id")
            for k in CLASS_IDS:
                grid[i, k] = float(c_sub.loc[k, "recall"])
        im = ax.imshow(grid, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_title(f"{MODEL_DISPLAY[model_id]} — Per-Class Recall across Conditions", fontsize=11)
        ax.set_yticks(np.arange(len(condition_ids)))
        ax.set_yticklabels(cond_labels, fontsize=8)
        ax.set_xticks(CLASS_IDS)
        ax.set_xticklabels([str(c) for c in CLASS_IDS], fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01, label="Recall")
    axes[-1].set_xlabel("GTSRB43 class_id (0–42)")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", choices=list(MODEL_ORDER), default=list(MODEL_ORDER))
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=[c.condition_id for c in CONDITION_SPECS],
        default=[c.condition_id for c in CONDITION_SPECS],
    )
    parser.add_argument("--hog-batch-size", type=int, default=128)
    parser.add_argument("--cnn-batch-size", type=int, default=64)
    parser.add_argument("--mobilenet-batch-size", type=int, default=32)
    parser.add_argument("--single-latency-samples", type=int, default=150)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if "clean" not in args.conditions:
        raise ValueError("'clean' condition must be included to compute degradation drops.")

    output_dir = args.output_dir.resolve()
    class_reports_dir = output_dir / "classification_reports"
    cm_dir = output_dir / "confusion_matrices"
    charts_dir = output_dir / "charts"
    for directory in (output_dir, class_reports_dir, cm_dir, charts_dir):
        directory.mkdir(parents=True, exist_ok=True)

    print("1) Verifying decontaminated manifest and isolated robustness split...", flush=True)
    _, rob_paths, rob_labels, manifest_audit = verify_robustness_manifest(args.manifest, PROJECT_ROOT)
    print(
        f"   Manifest OK: robustness={manifest_audit['robustness_samples']} images, "
        f"classes={manifest_audit['robustness_classes_count']}, tracks={manifest_audit['robustness_tracks']}, "
        f"hash_overlap={manifest_audit['robustness_vs_train_val_hash_overlap']}, "
        f"track_overlap={manifest_audit['robustness_vs_train_val_track_overlap']}",
        flush=True,
    )

    conditions: list[DegradationCondition] = [CONDITION_BY_ID[cid] for cid in args.conditions]
    selected_models: list[str] = list(args.models)
    hardware = _hardware_info()

    all_results: dict[str, dict[str, Any]] = {}
    checkpoints_info: dict[str, dict[str, Any]] = {}
    latency_payload: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware,
        "models": {},
    }
    summary_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    latency_rows: list[dict[str, Any]] = []

    for model_id in selected_models:
        print(f"\n2) Loading model runtime: {MODEL_DISPLAY[model_id]} ...", flush=True)
        if model_id == "hog_svm":
            runtime = load_hog_svm_runtime(PROJECT_ROOT)
            batch_size = int(args.hog_batch_size)
            preprocess_desc = "Grayscale (L) -> Bilinear 64x64 -> HOG (orientations=9, 8x8 cell, 2x2 block, L2-Hys, sqrt) -> LinearSVC decision_function (no calibrated probability)."
        else:
            runtime = load_keras_runtime(PROJECT_ROOT, model_id)
            batch_size = int(args.cnn_batch_size if model_id == "deep_cnn" else args.mobilenet_batch_size)
            if model_id == "deep_cnn":
                preprocess_desc = "RGB -> Bilinear 64x64 -> float32 / 255.0 [0,1] -> Deep CNN (training=False, augmentation OFF). Caveat Phase 5.1 applies to training only."
            else:
                preprocess_desc = "RGB -> Bilinear 64x64 -> float32 / 255.0 [0,1] -> embedded MobileNetV2Preprocess (*255 -> preprocess_input [-1,1]) -> MobileNetV2 (training=False, augmentation OFF)."

        checkpoints_info[model_id] = {
            "display_name": MODEL_DISPLAY[model_id],
            "checkpoint_path": runtime.checkpoint_path.as_posix(),
            "checkpoint_sha256": runtime.checkpoint_sha256,
            "checkpoint_bytes": int(runtime.checkpoint_path.stat().st_size),
            "preprocessing_contract": preprocess_desc,
            "batch_size": batch_size,
        }

        print(f"   Measuring warm single-image latency (n={args.single_latency_samples})...", flush=True)
        single_lat = measure_single_image_latency(
            model_id=model_id,
            runtime=runtime,
            image_paths=rob_paths,
            sample_size=int(args.single_latency_samples),
            warmup_runs=5,
        )
        print(
            f"   Single-image median (ms): pre={single_lat['preprocessing_median_seconds']*1000:.2f} | "
            f"inf={single_lat['inference_median_seconds']*1000:.2f} | "
            f"e2e={single_lat['end_to_end_median_seconds']*1000:.2f}",
            flush=True,
        )

        model_conditions: dict[str, Any] = {}
        for cond in conditions:
            if model_id == "hog_svm":
                res = evaluate_hog_svm_condition(
                    runtime, rob_paths, rob_labels, cond, batch_size=batch_size, base_seed=int(args.seed)
                )
            else:
                res = evaluate_keras_condition(
                    runtime, rob_paths, rob_labels, cond, batch_size=batch_size, base_seed=int(args.seed)
                )
            model_conditions[cond.condition_id] = res
            m = res["metrics"]
            bl = res["batch_latency"]
            print(
                f"   [{model_id:11s} | {cond.condition_id:22s}] "
                f"acc={m['accuracy']:.4f} f1_macro={m['f1_macro']:.4f} f1_w={m['f1_weighted']:.4f} "
                f"({m['correct_count']}/{m['total_count']}) | "
                f"pre={bl['preprocessing_total_seconds']:.2f}s inf={bl['inference_total_seconds']:.2f}s "
                f"e2e={bl['end_to_end_total_seconds']:.2f}s ({bl['end_to_end_images_per_second']:.1f} img/s)",
                flush=True,
            )

        clean_metrics = model_conditions["clean"]["metrics"]
        for cond in conditions:
            cid = cond.condition_id
            res = model_conditions[cid]
            m = res["metrics"]
            deltas = compute_degradation_deltas(clean_metrics, m)
            res["degradation_vs_clean"] = deltas
            bl = res["batch_latency"]

            # Save 43-class classification report CSV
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
            pd.DataFrame(cr_rows).to_csv(
                class_reports_dir / f"{model_id}_{cid}_classification_report.csv", index=False
            )

            # Save 43x43 confusion matrix CSV (+ PNG for key conditions)
            cm_arr = np.asarray(m["confusion_matrix"], dtype=np.int64)
            pd.DataFrame(cm_arr, index=CLASS_IDS, columns=CLASS_IDS).to_csv(
                cm_dir / f"{model_id}_{cid}_confusion_matrix.csv", index_label="true_class"
            )
            if cid in KEY_CONFUSION_CONDITIONS:
                _save_confusion_matrix_png(
                    cm_arr,
                    title=f"{MODEL_SHORT[model_id]} — {cond.display_name} (Acc={m['accuracy']:.4f}, F1={m['f1_macro']:.4f})",
                    output_path=cm_dir / f"{model_id}_{cid}_confusion_matrix.png",
                )

            summary_rows.append(
                {
                    "model_id": model_id,
                    "model_name": MODEL_DISPLAY[model_id],
                    "score_type": res["score_type"],
                    "condition_id": cid,
                    "family": cond.family,
                    "severity": cond.severity,
                    "condition_name": cond.display_name,
                    "accuracy": m["accuracy"],
                    "precision_macro": m["precision_macro"],
                    "recall_macro": m["recall_macro"],
                    "f1_macro": m["f1_macro"],
                    "f1_weighted": m["f1_weighted"],
                    "correct_count": m["correct_count"],
                    "error_count": m["error_count"],
                    "total_count": m["total_count"],
                    "accuracy_drop_vs_clean": deltas["accuracy_drop_vs_clean"],
                    "f1_macro_drop_vs_clean": deltas["f1_macro_drop_vs_clean"],
                    "accuracy_relative_drop_pct": deltas["accuracy_relative_drop_pct"],
                    "f1_macro_relative_drop_pct": deltas["f1_macro_relative_drop_pct"],
                    "most_affected_class_id": deltas["most_affected_classes"][0]["class_id"],
                    "most_affected_class_f1_drop": deltas["most_affected_classes"][0]["f1_drop"],
                    "best_preserved_class_id": deltas["best_preserved_classes"][0]["class_id"],
                    "best_preserved_class_f1": deltas["best_preserved_classes"][0]["cond_f1"],
                    "batch_size": bl["batch_size"],
                    "batch_preprocessing_seconds": bl["preprocessing_total_seconds"],
                    "batch_inference_seconds": bl["inference_total_seconds"],
                    "batch_end_to_end_seconds": bl["end_to_end_total_seconds"],
                    "batch_inference_images_per_sec": bl["inference_images_per_second"],
                    "batch_end_to_end_images_per_sec": bl["end_to_end_images_per_second"],
                }
            )

            for k in CLASS_IDS:
                c_clean = clean_metrics["per_class"][k]
                c_curr = m["per_class"][k]
                per_class_rows.append(
                    {
                        "model_id": model_id,
                        "condition_id": cid,
                        "family": cond.family,
                        "severity": cond.severity,
                        "class_id": k,
                        "support": c_curr["support"],
                        "precision": c_curr["precision"],
                        "recall": c_curr["recall"],
                        "f1_score": c_curr["f1_score"],
                        "clean_recall": c_clean["recall"],
                        "clean_f1": c_clean["f1_score"],
                        "recall_drop_vs_clean": c_clean["recall"] - c_curr["recall"],
                        "f1_drop_vs_clean": c_clean["f1_score"] - c_curr["f1_score"],
                    }
                )

        clean_bl = model_conditions["clean"]["batch_latency"]
        latency_payload["models"][model_id] = {
            "display_name": MODEL_DISPLAY[model_id],
            "batch_clean": clean_bl,
            "single_image_after_warmup": single_lat,
            "batch_by_condition": {cid: model_conditions[cid]["batch_latency"] for cid in args.conditions},
        }
        latency_rows.append(
            {
                "model_id": model_id,
                "model_name": MODEL_DISPLAY[model_id],
                "batch_size": clean_bl["batch_size"],
                "batch_samples": clean_bl["samples"],
                "batch_preprocess_total_s": clean_bl["preprocessing_total_seconds"],
                "batch_inference_total_s": clean_bl["inference_total_seconds"],
                "batch_e2e_total_s": clean_bl["end_to_end_total_seconds"],
                "batch_preprocess_ms_per_img": clean_bl["preprocessing_seconds_per_image"] * 1000.0,
                "batch_inference_ms_per_img": clean_bl["inference_seconds_per_image"] * 1000.0,
                "batch_e2e_ms_per_img": clean_bl["end_to_end_seconds_per_image"] * 1000.0,
                "batch_inference_img_per_s": clean_bl["inference_images_per_second"],
                "batch_e2e_img_per_s": clean_bl["end_to_end_images_per_second"],
                "single_samples": single_lat["samples"],
                "single_preprocess_median_ms": single_lat["preprocessing_median_seconds"] * 1000.0,
                "single_inference_median_ms": single_lat["inference_median_seconds"] * 1000.0,
                "single_e2e_median_ms": single_lat["end_to_end_median_seconds"] * 1000.0,
                "single_e2e_mean_ms": single_lat["end_to_end_mean_seconds"] * 1000.0,
                "single_e2e_p95_ms": single_lat["end_to_end_p95_seconds"] * 1000.0,
                "single_e2e_img_per_s": single_lat["end_to_end_images_per_second"],
            }
        )

        all_results[model_id] = model_conditions

    summary_df = pd.DataFrame(summary_rows)
    per_class_df = pd.DataFrame(per_class_rows)
    latency_df = pd.DataFrame(latency_rows)

    summary_df.to_csv(output_dir / "robustness_summary_comparison.csv", index=False)
    per_class_df.to_csv(output_dir / "robustness_per_class.csv", index=False)
    latency_df.to_csv(output_dir / "robustness_latency_summary.csv", index=False)
    (output_dir / "robustness_latency.json").write_text(
        json.dumps(to_serializable(latency_payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    metrics_doc = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 8 — Robustness Evaluation",
        "seed": int(args.seed),
        "policy": {
            "evaluation_only": True,
            "retraining_or_finetuning_performed": False,
            "checkpoints_modified": False,
            "manifest_modified": False,
            "official_test_used": False,
            "robustness_used_for_tuning": False,
            "legacy58_modified": False,
            "training_augmentation_disabled": True,
            "hog_svm_fake_confidence_shown": False,
        },
        "inherited_caveats": [
            "Phase 5.1: Deep CNN checkpoints retain RandomContrast.value_range=(0,255) from training; inference runs with training=False (augmentation disabled).",
            "Phase 6: MobileNetV2 achieved lower validation metrics (53.91% Acc / 44.89% F1-macro) and remains labeled as an experimental model.",
            "Phase 8 degradations are synthetic in-memory image simulations (Gaussian blur, linear low-light scaling, additive Gaussian noise) and are not equivalent to real-world road capture.",
        ],
        "manifest_audit": manifest_audit,
        "hardware": hardware,
        "checkpoints": checkpoints_info,
        "conditions": [asdict(c) for c in conditions],
        "results": all_results,
    }
    (output_dir / "robustness_metrics.json").write_text(
        json.dumps(to_serializable(metrics_doc), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("\n3) Rendering Phase 8 robustness charts...", flush=True)
    _plot_severity_curves(
        summary_df,
        metric_col="accuracy",
        ylabel="Accuracy",
        title_prefix="Accuracy vs Degradation Severity",
        output_path=charts_dir / "robustness_accuracy_by_severity.png",
        models=selected_models,
    )
    _plot_severity_curves(
        summary_df,
        metric_col="f1_macro",
        ylabel="F1-macro",
        title_prefix="F1-macro vs Degradation Severity",
        output_path=charts_dir / "robustness_f1_macro_by_severity.png",
        models=selected_models,
    )
    _plot_drop_vs_clean(
        summary_df,
        output_path=charts_dir / "robustness_drop_vs_clean.png",
        models=selected_models,
        condition_ids=args.conditions,
    )
    _plot_overview_heatmap(
        summary_df,
        output_path=charts_dir / "robustness_overview_heatmap.png",
        models=selected_models,
        condition_ids=args.conditions,
    )
    _plot_per_class_recall_heatmap(
        per_class_df,
        output_path=charts_dir / "robustness_per_class_recall_heatmap.png",
        models=selected_models,
        condition_ids=args.conditions,
    )

    print(f"\nPhase 8 artifacts saved under: {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
