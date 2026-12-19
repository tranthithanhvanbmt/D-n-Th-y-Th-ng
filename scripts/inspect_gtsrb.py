"""Inspect raw GTSRB files and export reproducible manifests for Phase 3."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_CLASS_IDS = tuple(range(43))
TRACK_PATTERN = re.compile(r"^(?P<track_id>\d{5})_(?P<frame_id>\d{5})\.ppm$")
BUFFER_SIZE = 1024 * 1024


@dataclass(frozen=True)
class ImageMeta:
    width: int
    height: int
    mode: str
    image_format: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(BUFFER_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_image_meta(path: Path) -> ImageMeta:
    with Image.open(path) as image:
        image.load()
        width, height = image.size
        return ImageMeta(
            width=width,
            height=height,
            mode=image.mode,
            image_format=(image.format or "").upper(),
        )


def parse_int(value: str, field: str, row_index: int, owner: str) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Invalid integer in {owner} row {row_index}: {field}={value!r}") from exc


def inspect_training_set(train_root: Path) -> tuple[pd.DataFrame, dict]:
    records: list[dict] = []
    errors = {
        "missing_annotation_csv": [],
        "missing_image_from_annotation": [],
        "unlabeled_images": [],
        "class_id_mismatch": [],
        "unreadable_images": [],
        "shape_mismatch": [],
        "invalid_filename_pattern": [],
        "duplicate_annotation_rows": [],
    }
    class_counts: dict[int, int] = {}
    class_track_counts: dict[int, int] = {}

    for class_id in TRAIN_CLASS_IDS:
        class_name = f"{class_id:05d}"
        class_dir = train_root / class_name
        annotation_path = class_dir / f"GT-{class_name}.csv"
        if not annotation_path.is_file():
            errors["missing_annotation_csv"].append(str(annotation_path))
            class_counts[class_id] = 0
            class_track_counts[class_id] = 0
            continue

        files_in_dir = {path.name for path in class_dir.glob("*.ppm") if path.is_file()}
        annotation_rows: dict[str, dict] = {}
        with annotation_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=";")
            for row_index, row in enumerate(reader, 2):
                filename = (row.get("Filename") or "").strip()
                if not filename:
                    continue
                if filename in annotation_rows:
                    errors["duplicate_annotation_rows"].append(
                        {"class_id": class_id, "filename": filename, "row": row_index}
                    )
                annotation_rows[filename] = {
                    "row_index": row_index,
                    "width": parse_int(row.get("Width", ""), "Width", row_index, str(annotation_path)),
                    "height": parse_int(row.get("Height", ""), "Height", row_index, str(annotation_path)),
                    "class_id": parse_int(row.get("ClassId", ""), "ClassId", row_index, str(annotation_path)),
                }

        track_ids = set()
        for filename, annotation in annotation_rows.items():
            image_path = class_dir / filename
            if not image_path.is_file():
                errors["missing_image_from_annotation"].append(
                    {"class_id": class_id, "filename": filename, "annotation": str(annotation_path)}
                )
                continue

            pattern_match = TRACK_PATTERN.fullmatch(filename)
            track_id = pattern_match.group("track_id") if pattern_match else ""
            frame_id = pattern_match.group("frame_id") if pattern_match else ""
            if not pattern_match:
                errors["invalid_filename_pattern"].append({"class_id": class_id, "filename": filename})
            else:
                track_ids.add(track_id)

            image_ok = True
            error_message = ""
            actual_width = -1
            actual_height = -1
            image_mode = ""
            image_format = ""
            file_hash = ""
            try:
                meta = read_image_meta(image_path)
                actual_width = meta.width
                actual_height = meta.height
                image_mode = meta.mode
                image_format = meta.image_format
                file_hash = sha256_file(image_path)
            except (UnidentifiedImageError, OSError) as exc:
                image_ok = False
                error_message = str(exc)
                errors["unreadable_images"].append(
                    {"class_id": class_id, "filename": filename, "error": str(exc)}
                )

            if annotation["class_id"] != class_id:
                errors["class_id_mismatch"].append(
                    {
                        "class_id": class_id,
                        "filename": filename,
                        "annotation_class_id": annotation["class_id"],
                    }
                )

            if image_ok and (annotation["width"] != actual_width or annotation["height"] != actual_height):
                errors["shape_mismatch"].append(
                    {
                        "class_id": class_id,
                        "filename": filename,
                        "annotation_width": annotation["width"],
                        "annotation_height": annotation["height"],
                        "actual_width": actual_width,
                        "actual_height": actual_height,
                    }
                )

            records.append(
                {
                    "source": "train",
                    "class_id": class_id,
                    "filename": filename,
                    "relative_path": image_path.relative_to(PROJECT_ROOT).as_posix(),
                    "annotation_path": annotation_path.relative_to(PROJECT_ROOT).as_posix(),
                    "annotation_present": True,
                    "annotation_class_id": annotation["class_id"],
                    "annotation_width": annotation["width"],
                    "annotation_height": annotation["height"],
                    "actual_width": actual_width,
                    "actual_height": actual_height,
                    "image_mode": image_mode,
                    "image_format": image_format,
                    "image_ok": image_ok,
                    "error": error_message,
                    "track_id": track_id,
                    "frame_id": frame_id,
                    "sha256": file_hash,
                }
            )

        unlabeled = sorted(files_in_dir - set(annotation_rows))
        for filename in unlabeled:
            image_path = class_dir / filename
            pattern_match = TRACK_PATTERN.fullmatch(filename)
            track_id = pattern_match.group("track_id") if pattern_match else ""
            frame_id = pattern_match.group("frame_id") if pattern_match else ""
            image_ok = True
            error_message = ""
            actual_width = -1
            actual_height = -1
            image_mode = ""
            image_format = ""
            file_hash = ""
            try:
                meta = read_image_meta(image_path)
                actual_width = meta.width
                actual_height = meta.height
                image_mode = meta.mode
                image_format = meta.image_format
                file_hash = sha256_file(image_path)
            except (UnidentifiedImageError, OSError) as exc:
                image_ok = False
                error_message = str(exc)
            if track_id:
                track_ids.add(track_id)
            errors["unlabeled_images"].append({"class_id": class_id, "filename": filename})
            if not pattern_match:
                errors["invalid_filename_pattern"].append({"class_id": class_id, "filename": filename})
            records.append(
                {
                    "source": "train",
                    "class_id": class_id,
                    "filename": filename,
                    "relative_path": image_path.relative_to(PROJECT_ROOT).as_posix(),
                    "annotation_path": annotation_path.relative_to(PROJECT_ROOT).as_posix(),
                    "annotation_present": False,
                    "annotation_class_id": "",
                    "annotation_width": "",
                    "annotation_height": "",
                    "actual_width": actual_width,
                    "actual_height": actual_height,
                    "image_mode": image_mode,
                    "image_format": image_format,
                    "image_ok": image_ok,
                    "error": error_message,
                    "track_id": track_id,
                    "frame_id": frame_id,
                    "sha256": file_hash,
                }
            )

        class_records = [row for row in records if row["source"] == "train" and row["class_id"] == class_id]
        class_counts[class_id] = sum(1 for row in class_records if row["image_ok"])
        class_track_counts[class_id] = len(track_ids)

    summary = {
        "class_counts": class_counts,
        "class_track_counts": class_track_counts,
        "errors": errors,
    }
    return pd.DataFrame.from_records(records), summary


def inspect_test_set(test_root: Path, gt_csv: Path) -> tuple[pd.DataFrame, dict]:
    records: list[dict] = []
    errors = {
        "missing_image_from_annotation": [],
        "unlabeled_images": [],
        "unreadable_images": [],
        "shape_mismatch": [],
        "duplicate_annotation_rows": [],
    }

    annotation_rows: dict[str, dict] = {}
    with gt_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        for row_index, row in enumerate(reader, 2):
            filename = (row.get("Filename") or "").strip()
            if not filename:
                continue
            if filename in annotation_rows:
                errors["duplicate_annotation_rows"].append({"filename": filename, "row": row_index})
            annotation_rows[filename] = {
                "row_index": row_index,
                "width": parse_int(row.get("Width", ""), "Width", row_index, str(gt_csv)),
                "height": parse_int(row.get("Height", ""), "Height", row_index, str(gt_csv)),
                "class_id": parse_int(row.get("ClassId", ""), "ClassId", row_index, str(gt_csv)),
            }

    files_in_dir = {path.name for path in test_root.glob("*.ppm") if path.is_file()}

    for filename, annotation in annotation_rows.items():
        image_path = test_root / filename
        if not image_path.is_file():
            errors["missing_image_from_annotation"].append({"filename": filename, "annotation": str(gt_csv)})
            continue

        image_ok = True
        error_message = ""
        actual_width = -1
        actual_height = -1
        image_mode = ""
        image_format = ""
        file_hash = ""
        try:
            meta = read_image_meta(image_path)
            actual_width = meta.width
            actual_height = meta.height
            image_mode = meta.mode
            image_format = meta.image_format
            file_hash = sha256_file(image_path)
        except (UnidentifiedImageError, OSError) as exc:
            image_ok = False
            error_message = str(exc)
            errors["unreadable_images"].append({"filename": filename, "error": str(exc)})

        if image_ok and (annotation["width"] != actual_width or annotation["height"] != actual_height):
            errors["shape_mismatch"].append(
                {
                    "filename": filename,
                    "annotation_width": annotation["width"],
                    "annotation_height": annotation["height"],
                    "actual_width": actual_width,
                    "actual_height": actual_height,
                }
            )

        records.append(
            {
                "source": "test",
                "class_id": annotation["class_id"],
                "filename": filename,
                "relative_path": image_path.relative_to(PROJECT_ROOT).as_posix(),
                "annotation_path": gt_csv.relative_to(PROJECT_ROOT).as_posix(),
                "annotation_present": True,
                "annotation_class_id": annotation["class_id"],
                "annotation_width": annotation["width"],
                "annotation_height": annotation["height"],
                "actual_width": actual_width,
                "actual_height": actual_height,
                "image_mode": image_mode,
                "image_format": image_format,
                "image_ok": image_ok,
                "error": error_message,
                "track_id": "",
                "frame_id": "",
                "sha256": file_hash,
            }
        )

    for filename in sorted(files_in_dir - set(annotation_rows)):
        image_path = test_root / filename
        image_ok = True
        error_message = ""
        actual_width = -1
        actual_height = -1
        image_mode = ""
        image_format = ""
        file_hash = ""
        try:
            meta = read_image_meta(image_path)
            actual_width = meta.width
            actual_height = meta.height
            image_mode = meta.mode
            image_format = meta.image_format
            file_hash = sha256_file(image_path)
        except (UnidentifiedImageError, OSError) as exc:
            image_ok = False
            error_message = str(exc)
        errors["unlabeled_images"].append({"filename": filename})
        records.append(
            {
                "source": "test",
                "class_id": "",
                "filename": filename,
                "relative_path": image_path.relative_to(PROJECT_ROOT).as_posix(),
                "annotation_path": gt_csv.relative_to(PROJECT_ROOT).as_posix(),
                "annotation_present": False,
                "annotation_class_id": "",
                "annotation_width": "",
                "annotation_height": "",
                "actual_width": actual_width,
                "actual_height": actual_height,
                "image_mode": image_mode,
                "image_format": image_format,
                "image_ok": image_ok,
                "error": error_message,
                "track_id": "",
                "frame_id": "",
                "sha256": file_hash,
            }
        )

    class_counts = defaultdict(int)
    for row in records:
        if row["annotation_present"] and row["image_ok"]:
            class_counts[int(row["class_id"])] += 1

    summary = {
        "class_counts": {int(class_id): count for class_id, count in sorted(class_counts.items())},
        "errors": errors,
    }
    return pd.DataFrame.from_records(records), summary


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def build_summary(train_df: pd.DataFrame, test_df: pd.DataFrame, train_info: dict, test_info: dict) -> dict:
    def dimensions(frame: pd.DataFrame) -> dict:
        valid = frame[(frame["image_ok"] == True) & (frame["actual_width"] > 0) & (frame["actual_height"] > 0)]
        if valid.empty:
            return {
                "min_width": None,
                "max_width": None,
                "min_height": None,
                "max_height": None,
                "mean_width": None,
                "mean_height": None,
            }
        return {
            "min_width": int(valid["actual_width"].min()),
            "max_width": int(valid["actual_width"].max()),
            "min_height": int(valid["actual_height"].min()),
            "max_height": int(valid["actual_height"].max()),
            "mean_width": float(valid["actual_width"].mean()),
            "mean_height": float(valid["actual_height"].mean()),
        }

    train_valid = train_df[(train_df["annotation_present"] == True)]
    test_valid = test_df[(test_df["annotation_present"] == True)]

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": "gtsrb43",
        "train": {
            "images_total": int(train_df.shape[0]),
            "images_annotated": int(train_valid.shape[0]),
            "images_readable": int((train_df["image_ok"] == True).sum()),
            "class_counts": train_info["class_counts"],
            "class_track_counts": train_info["class_track_counts"],
            "dimensions": dimensions(train_df),
            "errors": {key: int(len(value)) for key, value in train_info["errors"].items()},
        },
        "test": {
            "images_total": int(test_df.shape[0]),
            "images_annotated": int(test_valid.shape[0]),
            "images_readable": int((test_df["image_ok"] == True).sum()),
            "class_counts": test_info["class_counts"],
            "dimensions": dimensions(test_df),
            "errors": {key: int(len(value)) for key, value in test_info["errors"].items()},
        },
        "track_rule": "Training filenames follow XXXXX_YYYYY.ppm where XXXXX is class-local physical sign track ID; official test images are random order without track structure.",
        "error_samples": {
            "train": train_info["errors"],
            "test": test_info["errors"],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "raw" / "gtsrb")
    parser.add_argument("--manifest-dir", type=Path, default=PROJECT_ROOT / "data" / "manifests")
    args = parser.parse_args(argv)

    data_root = args.data_root.resolve()
    train_root = data_root / "GTSRB_Final_Training_Images"
    test_root = data_root / "GTSRB_Final_Test_Images"
    test_gt = data_root / "GT-final_test.csv"

    if not train_root.is_dir():
        raise FileNotFoundError(f"Missing training directory: {train_root}")
    if not test_root.is_dir():
        raise FileNotFoundError(f"Missing test directory: {test_root}")
    if not test_gt.is_file():
        raise FileNotFoundError(f"Missing test ground truth CSV: {test_gt}")

    print("Inspecting official training set...", flush=True)
    train_df, train_info = inspect_training_set(train_root)
    print("Inspecting official test set...", flush=True)
    test_df, test_info = inspect_test_set(test_root, test_gt)

    manifest_dir = args.manifest_dir.resolve()
    manifest_dir.mkdir(parents=True, exist_ok=True)

    train_csv = manifest_dir / "gtsrb_train_inventory.csv"
    test_csv = manifest_dir / "gtsrb_test_inventory.csv"
    inspection_json = manifest_dir / "gtsrb_inspection.json"

    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    summary = build_summary(train_df, test_df, train_info, test_info)
    write_json(inspection_json, summary)

    print(f"Train inventory: {train_csv}", flush=True)
    print(f"Test inventory: {test_csv}", flush=True)
    print(f"Inspection summary: {inspection_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
