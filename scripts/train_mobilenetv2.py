"""Train GTSRB43 MobileNetV2 transfer learning with resumable two-stage checkpoints."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import f1_score

from src.gtsrb43.deep_cnn import (
    ImageDatasetConfig,
    build_tf_dataset,
    compute_balanced_class_weights,
    verify_split_separation,
)
from src.gtsrb43.hog_features import build_image_paths, load_split_manifest, select_split
from src.gtsrb43.mobilenetv2 import (
    AugmentationConfig,
    MobileNetV2Config,
    build_mobilenetv2_model,
    config_as_dict,
    configure_fine_tuning,
    set_seed,
)
from scripts.evaluate_mobilenetv2 import EXPECTED_SPLITS, evaluate_checkpoint, verify_development_manifest


DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "gtsrb43_track_split_seed42_decontaminated.csv"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "gtsrb43" / "mobilenetv2"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "phase6"


def _atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _atomic_model_save(model: tf.keras.Model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".partial.keras")
    if temporary.exists():
        temporary.unlink()
    model.save(temporary)
    temporary.replace(path)


class ValidationMacroF1Callback(tf.keras.callbacks.Callback):
    """Compute macro/weighted F1 from validation predictions for model selection."""

    def __init__(self, validation_dataset: tf.data.Dataset, y_true: np.ndarray) -> None:
        super().__init__()
        self.validation_dataset = validation_dataset
        self.y_true = np.asarray(y_true, dtype=np.int64)

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        logs = logs if logs is not None else {}
        probabilities = self.model.predict(self.validation_dataset, verbose=0)
        predicted = np.argmax(probabilities, axis=1)
        logs["val_f1_macro"] = float(f1_score(self.y_true, predicted, average="macro", zero_division=0))
        logs["val_f1_weighted"] = float(f1_score(self.y_true, predicted, average="weighted", zero_division=0))
        print(
            f"Epoch {epoch + 1}: val_f1_macro={logs['val_f1_macro']:.6f} "
            f"val_f1_weighted={logs['val_f1_weighted']:.6f}",
            flush=True,
        )


class EpochCheckpointCallback(tf.keras.callbacks.Callback):
    """Persist resumable model/state/history atomically after every completed epoch."""

    def __init__(
        self,
        stage: str,
        last_model_path: Path,
        state_path: Path,
        history_path: Path,
        epoch_log_path: Path,
        state: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> None:
        super().__init__()
        self.stage = stage
        self.last_model_path = last_model_path
        self.state_path = state_path
        self.history_path = history_path
        self.epoch_log_path = epoch_log_path
        self.state = state
        self.history = history
        self.epoch_started_at = 0.0

    def on_epoch_begin(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        self.epoch_started_at = perf_counter()

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        values = logs or {}
        stage_epoch = epoch + 1
        learning_rate = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        record = {
            "global_epoch": len(self.history) + 1,
            "stage": self.stage,
            "stage_epoch": stage_epoch,
            "loss": float(values.get("loss", float("nan"))),
            "accuracy": float(values.get("accuracy", float("nan"))),
            "val_loss": float(values.get("val_loss", float("nan"))),
            "val_accuracy": float(values.get("val_accuracy", float("nan"))),
            "val_f1_macro": float(values.get("val_f1_macro", float("nan"))),
            "val_f1_weighted": float(values.get("val_f1_weighted", float("nan"))),
            "learning_rate": learning_rate,
            "epoch_seconds": perf_counter() - self.epoch_started_at,
        }
        self.history.append(record)
        # Save checkpoint before advancing state: a crash in the small gap can repeat an
        # epoch, but cannot claim an epoch completed when its weights were not saved.
        _atomic_model_save(self.model, self.last_model_path)
        self.state["stage"] = self.stage
        self.state["stage_completed_epochs"] = stage_epoch
        self.state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json_write(self.state_path, self.state)
        _atomic_json_write(
            self.history_path,
            {"epochs": self.history, "training_seconds": sum(x["epoch_seconds"] for x in self.history)},
        )
        self.epoch_log_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.history).to_csv(self.epoch_log_path, index=False)
        print(
            f"Saved {self.stage} epoch {stage_epoch} | val_acc={record['val_accuracy']:.5f} "
            f"val_f1_macro={record['val_f1_macro']:.5f} | {record['epoch_seconds']:.1f}s",
            flush=True,
        )


def _windows_memory_gb() -> tuple[float | None, float | None]:
    if os.name != "nt":
        return None, None

    class MemoryStatus(ctypes.Structure):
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

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None, None
    return status.ullTotalPhys / (1024**3), status.ullAvailPhys / (1024**3)


def _read_json(path: Path, default: Any) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def _configure_optimizer(model: tf.keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )


def _stage_callbacks(
    stage: str,
    args: argparse.Namespace,
    model_dir: Path,
    report_dir: Path,
    state: dict[str, Any],
    history: list[dict[str, Any]],
    validation_dataset: tf.data.Dataset,
    validation_labels: np.ndarray,
) -> list[tf.keras.callbacks.Callback]:
    f1_callback = ValidationMacroF1Callback(validation_dataset, validation_labels)
    best_f1 = max((float(x["val_f1_macro"]) for x in history), default=None)
    callbacks: list[tf.keras.callbacks.Callback] = [
        f1_callback,
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_dir / "mobilenetv2_best.keras"),
            monitor="val_f1_macro",
            mode="max",
            save_best_only=True,
            initial_value_threshold=best_f1,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_f1_macro",
            mode="max",
            patience=args.early_stopping_patience,
            restore_best_weights=False,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_f1_macro",
            mode="max",
            factor=0.5,
            patience=args.reduce_lr_patience,
            min_lr=1e-7,
            verbose=1,
        ),
        EpochCheckpointCallback(
            stage=stage,
            last_model_path=model_dir / "mobilenetv2_last.keras",
            state_path=model_dir / "mobilenetv2_training_state.json",
            history_path=report_dir / "mobilenetv2_training_history.json",
            epoch_log_path=report_dir / "mobilenetv2_epoch_log.csv",
            state=state,
            history=history,
        ),
    ]
    return callbacks


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=8)
    parser.add_argument("--head-learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-5)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--reduce-lr-patience", type=int, default=2)
    parser.add_argument("--single-image-samples", type=int, default=150)
    return parser.parse_args(argv)


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = args.manifest.resolve()
    model_dir = args.model_dir.resolve()
    report_dir = args.report_dir.resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    state_path = model_dir / "mobilenetv2_training_state.json"
    last_path = model_dir / "mobilenetv2_last.keras"
    best_path = model_dir / "mobilenetv2_best.keras"
    training_metadata_path = model_dir / "mobilenetv2_training_metadata.json"
    history_path = report_dir / "mobilenetv2_training_history.json"

    set_seed(args.seed)
    frame, manifest_audit = verify_development_manifest(manifest_path)
    train_frame = select_split(frame, "train")
    validation_frame = select_split(frame, "validation")
    train_paths = build_image_paths(train_frame, PROJECT_ROOT)
    validation_paths = build_image_paths(validation_frame, PROJECT_ROOT)
    missing = [path for path in train_paths + validation_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing train/validation image; first missing path: {missing[0]}")
    verify_split_separation(train_paths, validation_paths)
    train_labels = train_frame["class_id"].to_numpy(dtype=np.int64)
    validation_labels = validation_frame["class_id"].to_numpy(dtype=np.int64)
    if sorted(np.unique(np.concatenate([train_labels, validation_labels])).tolist()) != list(range(43)):
        raise ValueError("Train/validation must cover class IDs 0..42")

    image_config = ImageDatasetConfig(width=64, height=64, channels=3, batch_size=args.batch_size, num_classes=43)
    model_config = MobileNetV2Config()
    augmentation_config = AugmentationConfig()
    train_dataset = build_tf_dataset(train_paths, train_labels, image_config, training=True, seed=args.seed)
    validation_dataset = build_tf_dataset(
        validation_paths, validation_labels, image_config, training=False, seed=args.seed
    )
    class_weights = compute_balanced_class_weights(train_labels, num_classes=43)

    total_ram, available_ram = _windows_memory_gb()
    hardware = {
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "ram_total_gb": total_ram,
        "ram_available_gb": available_ram,
        "tensorflow_version": tf.__version__,
        "tensorflow_built_with_cuda": tf.test.is_built_with_cuda(),
        "tensorflow_gpu_devices": [str(device) for device in tf.config.list_physical_devices("GPU")],
    }
    history_payload = _read_json(history_path, {"epochs": [], "training_seconds": 0.0})
    history: list[dict[str, Any]] = history_payload.get("epochs", [])
    state = _read_json(state_path, None)
    resuming_fine_tuning = bool(state is not None and state.get("stage") == "fine_tuning")
    if state is not None:
        if not last_path.is_file():
            raise FileNotFoundError("Training state exists but last checkpoint is missing; refusing a fresh restart")
        model = tf.keras.models.load_model(last_path)
        print(
            f"Resuming stage={state.get('stage')} completed_epochs={state.get('stage_completed_epochs', 0)} "
            f"from {last_path.name}",
            flush=True,
        )
    else:
        model = build_mobilenetv2_model(model_config, augmentation_config, seed=args.seed, weights="imagenet")
        _configure_optimizer(model, args.head_learning_rate)
        state = {
            "stage": "feature_extraction",
            "stage_completed_epochs": 0,
            "head_epochs_target": args.head_epochs,
            "fine_tune_epochs_target": args.fine_tune_epochs,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": args.seed,
        }
        _atomic_model_save(model, last_path)
        _atomic_json_write(state_path, state)

    config_payload = config_as_dict(model_config, augmentation_config)
    metadata = _read_json(training_metadata_path, {})
    metadata.update(
        {
            "created_at_utc": metadata.get("created_at_utc", datetime.now(timezone.utc).isoformat()),
            "seed": args.seed,
            "configuration": config_payload,
            "manifest_audit": manifest_audit,
            "hardware": hardware,
            "training": {
                "batch_size": args.batch_size,
                "head_epochs_target": args.head_epochs,
                "fine_tune_epochs_target": args.fine_tune_epochs,
                "head_learning_rate": args.head_learning_rate,
                "fine_tune_learning_rate": args.fine_tune_learning_rate,
                "early_stopping_patience": args.early_stopping_patience,
                "reduce_lr_patience": args.reduce_lr_patience,
                "class_weight": {str(k): v for k, v in class_weights.items()},
                "status": state.get("stage", "feature_extraction"),
            },
            "policy": {
                "official_test_used_for_training_or_tuning": False,
                "robustness_used_for_tuning_or_evaluation": False,
                "augmentation_on_validation": False,
                "horizontal_flip_used": False,
                "legacy58_modified": False,
                "phase4_phase5_models_modified": False,
            },
        }
    )
    _atomic_json_write(training_metadata_path, metadata)

    if state.get("stage") == "feature_extraction":
        completed = int(state.get("stage_completed_epochs", 0))
        if completed < args.head_epochs:
            callbacks = _stage_callbacks(
                "feature_extraction", args, model_dir, report_dir, state, history,
                validation_dataset, validation_labels,
            )
            model.fit(
                train_dataset,
                validation_data=validation_dataset,
                initial_epoch=completed,
                epochs=args.head_epochs,
                callbacks=callbacks,
                class_weight=class_weights,
                verbose=2,
            )
            state["stage_completed_epochs"] = max(
                int(state.get("stage_completed_epochs", 0)),
                max((int(x["stage_epoch"]) for x in history if x["stage"] == "feature_extraction"), default=0),
            )
        # Fine-tuning starts from the best feature-extraction weights, not a late
        # checkpoint whose validation F1 may have regressed.
        if not best_path.is_file():
            raise FileNotFoundError("Feature-extraction stage completed without a best checkpoint")
        model = tf.keras.models.load_model(best_path)
        configure_fine_tuning(model, model_config.fine_tune_last_layers)
        _configure_optimizer(model, args.fine_tune_learning_rate)
        state = {
            **state,
            "stage": "fine_tuning",
            "stage_completed_epochs": 0,
            "fine_tuning_started_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_model_save(model, last_path)
        _atomic_json_write(state_path, state)

    if state.get("stage") == "fine_tuning":
        completed = int(state.get("stage_completed_epochs", 0))
        if completed < args.fine_tune_epochs:
            # When continuing an interrupted fine-tuning stage, keep the loaded
            # optimizer state/LR. The stage transition from feature extraction
            # already compiled with the fine-tuning learning rate.
            if not resuming_fine_tuning:
                _configure_optimizer(model, args.fine_tune_learning_rate)
            callbacks = _stage_callbacks(
                "fine_tuning", args, model_dir, report_dir, state, history,
                validation_dataset, validation_labels,
            )
            model.fit(
                train_dataset,
                validation_data=validation_dataset,
                initial_epoch=completed,
                epochs=args.fine_tune_epochs,
                callbacks=callbacks,
                class_weight=class_weights,
                verbose=2,
            )
        state["stage"] = "complete"
        state["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json_write(state_path, state)
    elif state.get("stage") == "complete":
        print("Training state already complete; evaluating the saved best checkpoint.", flush=True)
    else:
        raise ValueError(f"Unrecognized training stage in state file: {state.get('stage')}")

    if not best_path.is_file():
        raise FileNotFoundError("No best checkpoint was saved by validation F1-macro")
    history = _read_json(history_path, {"epochs": []}).get("epochs", [])
    best_epoch = max(history, key=lambda row: float(row["val_f1_macro"])) if history else {}
    metadata = _read_json(training_metadata_path, {})
    training = metadata.get("training", {})
    training.update(
        {
            "status": "complete",
            "head_epochs_completed": sum(x["stage"] == "feature_extraction" for x in history),
            "fine_tune_epochs_completed": sum(x["stage"] == "fine_tuning" for x in history),
            "training_seconds": sum(float(x["epoch_seconds"]) for x in history),
            "best_epoch": best_epoch.get("global_epoch"),
            "best_epoch_stage": best_epoch.get("stage"),
            "best_epoch_stage_index": best_epoch.get("stage_epoch"),
            "best_val_f1_macro": best_epoch.get("val_f1_macro"),
            "checkpoint_sha256": None,
        }
    )
    metadata["training"] = training
    _atomic_json_write(training_metadata_path, metadata)

    result = evaluate_checkpoint(manifest_path, model_dir, report_dir, best_path)
    metadata = _read_json(training_metadata_path, {})
    metadata["model"].update({"best_checkpoint": best_path.as_posix()})
    metadata["training"]["best_epoch"] = best_epoch.get("global_epoch")
    _atomic_json_write(training_metadata_path, metadata)
    # The evaluator consumes metadata to write the report; persist the final
    # training state and metadata without changing any older phase artifacts.
    return {"evaluation": result, "training_metadata": metadata, "hardware": hardware, "manifest": manifest_audit}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.batch_size <= 0 or args.head_epochs <= 0 or args.fine_tune_epochs <= 0:
        raise ValueError("batch size and epoch targets must be positive")
    result = run_training(args)
    metrics = result["evaluation"]["metrics"]
    print(f"Validation accuracy: {metrics['accuracy']:.6f}")
    print(f"Validation F1-macro: {metrics['f1_macro']:.6f}")
    print(f"Report: {PROJECT_ROOT / 'PHASE6_MOBILENETV2_REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
