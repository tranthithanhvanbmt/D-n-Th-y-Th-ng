"""Utilities for reproducible HOG feature extraction on GTSRB43 manifests."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog


@dataclass(frozen=True)
class ImagePreprocessConfig:
    """Image preprocessing settings used before HOG extraction."""

    width: int = 64
    height: int = 64
    convert_mode: str = "L"


@dataclass(frozen=True)
class HogConfig:
    """HOG extraction parameters."""

    orientations: int = 9
    pixels_per_cell: tuple[int, int] = (8, 8)
    cells_per_block: tuple[int, int] = (2, 2)
    block_norm: str = "L2-Hys"
    transform_sqrt: bool = True


def load_split_manifest(path: Path) -> pd.DataFrame:
    """Load split manifest with stable dtypes."""

    frame = pd.read_csv(
        path,
        dtype={
            "source": "string",
            "class_id": "int64",
            "track_id": "string",
            "frame_id": "int64",
            "filename": "string",
            "relative_path": "string",
            "actual_width": "int64",
            "actual_height": "int64",
            "sha256": "string",
            "split": "string",
        },
    )
    required_columns = {
        "source",
        "class_id",
        "track_id",
        "frame_id",
        "filename",
        "relative_path",
        "actual_width",
        "actual_height",
        "sha256",
        "split",
    }
    missing = required_columns.difference(frame.columns)
    if missing:
        missing_str = ", ".join(sorted(missing))
        raise ValueError(f"Manifest missing columns: {missing_str}")

    frame["source"] = frame["source"].fillna("").astype("string")
    frame["track_id"] = frame["track_id"].fillna("").astype("string")
    frame["filename"] = frame["filename"].fillna("").astype("string")
    frame["relative_path"] = frame["relative_path"].fillna("").astype("string")
    frame["sha256"] = frame["sha256"].fillna("").astype("string")
    frame["split"] = frame["split"].fillna("").astype("string")
    return frame


def validate_expected_split_counts(frame: pd.DataFrame, expected: dict[str, int]) -> dict[str, int]:
    """Validate exact split counts required by project policy."""

    actual = frame["split"].value_counts().to_dict()
    for key, value in expected.items():
        actual_value = int(actual.get(key, 0))
        if actual_value != int(value):
            raise ValueError(
                "Split count mismatch for "
                f"{key!r}: expected {value}, got {actual_value}. "
                "Stop training and review manifest integrity."
            )
    extra = sorted(set(actual).difference(expected))
    if extra:
        raise ValueError(f"Manifest contains unexpected split names: {extra}")
    return {key: int(actual.get(key, 0)) for key in expected}


def build_image_paths(frame: pd.DataFrame, project_root: Path) -> list[Path]:
    """Resolve relative image paths in the manifest to absolute filesystem paths."""

    paths: list[Path] = []
    for rel in frame["relative_path"].tolist():
        if not rel:
            raise ValueError("Manifest contains empty relative_path values")
        path = project_root / str(rel)
        if not path.is_file():
            raise FileNotFoundError(f"Missing image file listed in manifest: {path}")
        paths.append(path)
    return paths


class HogFeatureExtractor:
    """Preprocess images and extract HOG vectors."""

    def __init__(self, preprocess_config: ImagePreprocessConfig, hog_config: HogConfig) -> None:
        self.preprocess_config = preprocess_config
        self.hog_config = hog_config

    def preprocess_image(self, image_path: Path) -> np.ndarray:
        with Image.open(image_path) as image:
            gray = image.convert(self.preprocess_config.convert_mode)
            resized = gray.resize(
                (self.preprocess_config.width, self.preprocess_config.height),
                resample=Image.Resampling.BILINEAR,
            )
            array = np.asarray(resized, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(f"Expected 2D grayscale image after preprocessing: {image_path}")
        return array

    def extract_hog(self, image_array: np.ndarray) -> np.ndarray:
        cfg = self.hog_config
        feature = hog(
            image_array,
            orientations=cfg.orientations,
            pixels_per_cell=cfg.pixels_per_cell,
            cells_per_block=cfg.cells_per_block,
            block_norm=cfg.block_norm,
            transform_sqrt=cfg.transform_sqrt,
            feature_vector=True,
        )
        return feature.astype(np.float32, copy=False)

    def extract_from_paths(
        self,
        image_paths: Sequence[Path],
        labels: np.ndarray | None = None,
        batch_size: int = 512,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        features: list[np.ndarray] = []
        kept_labels: list[int] | None = [] if labels is not None else None

        total = len(image_paths)
        for start in range(0, total, batch_size):
            end = min(total, start + batch_size)
            batch_paths = image_paths[start:end]
            for i, image_path in enumerate(batch_paths):
                feature = self.extract_hog(self.preprocess_image(image_path))
                features.append(feature)
                if kept_labels is not None and labels is not None:
                    kept_labels.append(int(labels[start + i]))

        if not features:
            raise ValueError("No features were extracted")

        matrix = np.vstack(features).astype(np.float32, copy=False)
        label_array = np.asarray(kept_labels, dtype=np.int64) if kept_labels is not None else None
        return matrix, label_array

    def to_dict(self) -> dict:
        return {
            "preprocess": asdict(self.preprocess_config),
            "hog": {
                "orientations": self.hog_config.orientations,
                "pixels_per_cell": list(self.hog_config.pixels_per_cell),
                "cells_per_block": list(self.hog_config.cells_per_block),
                "block_norm": self.hog_config.block_norm,
                "transform_sqrt": self.hog_config.transform_sqrt,
            },
        }


def select_split(frame: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Return deterministic ordering of one split."""

    subset = frame[frame["split"] == split_name].copy()
    if subset.empty:
        raise ValueError(f"Split {split_name!r} is empty in manifest")
    return subset.sort_values(["class_id", "track_id", "frame_id", "filename"]).reset_index(drop=True)
