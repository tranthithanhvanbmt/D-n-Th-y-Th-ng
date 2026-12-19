"""Evaluate saved HOG + LinearSVC bundle on a selected split from decontaminated manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.gtsrb43.hog_features import HogConfig, HogFeatureExtractor, ImagePreprocessConfig, build_image_paths, load_split_manifest, select_split
from src.gtsrb43.hog_svm import evaluate_predictions, load_bundle, measure_inference_seconds


DEFAULT_BUNDLE = PROJECT_ROOT / "models" / "gtsrb43" / "hog_svm" / "hog_svm_bundle.joblib"
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "gtsrb43_track_split_seed42_decontaminated.csv"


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


def parse_preprocess(cfg: dict) -> ImagePreprocessConfig:
    return ImagePreprocessConfig(
        width=int(cfg["width"]),
        height=int(cfg["height"]),
        convert_mode=str(cfg["convert_mode"]),
    )


def parse_hog(cfg: dict) -> HogConfig:
    return HogConfig(
        orientations=int(cfg["orientations"]),
        pixels_per_cell=(int(cfg["pixels_per_cell"][0]), int(cfg["pixels_per_cell"][1])),
        cells_per_block=(int(cfg["cells_per_block"][0]), int(cfg["cells_per_block"][1])),
        block_norm=str(cfg["block_norm"]),
        transform_sqrt=bool(cfg["transform_sqrt"]),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports" / "phase4" / "hog_svm_split_eval.json")
    args = parser.parse_args(argv)

    bundle = load_bundle(args.bundle.resolve())
    model = bundle["model"]
    class_ids = [int(x) for x in bundle["class_ids"]]
    preprocess_cfg = parse_preprocess(bundle["preprocess_config"])
    hog_cfg = parse_hog(bundle["hog_config"])

    split_df = load_split_manifest(args.manifest.resolve())
    eval_df = select_split(split_df, args.split)

    paths = build_image_paths(eval_df, PROJECT_ROOT)
    y_true = eval_df["class_id"].to_numpy(dtype=np.int64)

    extractor = HogFeatureExtractor(preprocess_cfg, hog_cfg)
    x_eval, y_kept = extractor.extract_from_paths(paths, labels=y_true, batch_size=args.batch_size)
    if y_kept is None:
        raise ValueError("Missing labels")

    infer = measure_inference_seconds(model, x_eval)
    metrics = evaluate_predictions(y_kept, infer["predictions"], class_ids)

    sample_path = paths[0]
    sample_feature, _ = extractor.extract_from_paths([sample_path], labels=np.array([int(y_kept[0])]), batch_size=1)
    sample_pred = int(model.predict(sample_feature)[0])

    payload = {
        "split": args.split,
        "rows": int(len(eval_df)),
        "feature_shape": [int(x_eval.shape[0]), int(x_eval.shape[1])],
        "metrics": metrics,
        "inference": {
            "total_seconds": infer["total_seconds"],
            "seconds_per_image": infer["seconds_per_image"],
            "images_per_second": infer["images_per_second"],
        },
        "sample_prediction": {
            "relative_path": str(eval_df.iloc[0]["relative_path"]),
            "true_class_id": int(y_kept[0]),
            "predicted_class_id": sample_pred,
        },
    }

    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(to_serializable(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Bundle: {args.bundle.resolve()}")
    print(f"Split: {args.split} rows={len(eval_df)}")
    print(f"Accuracy: {metrics['accuracy']:.6f}")
    print(f"F1 macro: {metrics['f1_macro']:.6f}")
    print(f"Output: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
