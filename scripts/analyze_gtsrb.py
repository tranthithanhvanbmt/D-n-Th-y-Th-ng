"""Generate EDA outputs and markdown report for GTSRB Phase 3."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_IDS = list(range(43))


def load_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "annotation_present" in frame.columns:
        frame["annotation_present"] = (
            frame["annotation_present"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
        )
    if "image_ok" in frame.columns:
        frame["image_ok"] = frame["image_ok"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    if "class_id" in frame.columns:
        frame["class_id"] = pd.to_numeric(frame["class_id"], errors="coerce").astype("Int64")
    return frame


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def draw_bar_chart(labels: list[str], values: list[int], title: str, output: Path, y_axis: str) -> None:
    width = max(1600, 40 * len(labels) + 360)
    height = 900
    margin_left = 120
    margin_right = 40
    margin_top = 100
    margin_bottom = 240
    chart_width = width - margin_left - margin_right
    chart_height = height - margin_top - margin_bottom

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    max_value = max(values) if values else 1
    max_value = max(max_value, 1)

    draw.rectangle(
        [margin_left, margin_top, margin_left + chart_width, margin_top + chart_height],
        outline="#444444",
        width=2,
    )

    bar_count = len(labels)
    if bar_count == 0:
        ensure_parent(output)
        image.save(output)
        return

    slot = chart_width / bar_count
    bar_width = max(4, int(slot * 0.7))
    for index, (label, value) in enumerate(zip(labels, values)):
        left = int(margin_left + index * slot + (slot - bar_width) / 2)
        bar_height = int((value / max_value) * (chart_height - 10))
        top = margin_top + chart_height - bar_height
        right = left + bar_width
        draw.rectangle([left, top, right, margin_top + chart_height], fill="#2e7d32")

        if index % max(1, bar_count // 12) == 0:
            draw.text((left - 8, margin_top + chart_height + 8), label, fill="black", font=font)

    for ratio in np.linspace(0, 1, num=6):
        y = int(margin_top + chart_height - ratio * chart_height)
        value = int(round(max_value * ratio))
        draw.line([(margin_left - 5, y), (margin_left + chart_width, y)], fill="#dddddd", width=1)
        draw.text((10, y - 6), str(value), fill="black", font=font)

    draw.text((margin_left, 32), title, fill="black", font=font)
    draw.text((12, margin_top - 16), y_axis, fill="black", font=font)
    draw.text((margin_left + chart_width // 2 - 60, height - 40), "Class / Bin", fill="black", font=font)

    ensure_parent(output)
    image.save(output)


def draw_histogram(values: np.ndarray, bins: int, title: str, output: Path, x_label: str) -> None:
    if values.size == 0:
        draw_bar_chart([], [], title, output, "Count")
        return

    counts, edges = np.histogram(values, bins=bins)
    labels = [f"{int(edges[i])}-{int(edges[i + 1])}" for i in range(len(edges) - 1)]
    draw_bar_chart(labels, counts.astype(int).tolist(), title, output, "Count")


def create_sample_grid(train_df: pd.DataFrame, output: Path, cell_size: int = 128) -> dict:
    font = ImageFont.load_default()
    columns = 7
    rows = 7
    header_height = 22
    grid = Image.new("RGB", (columns * cell_size, rows * (cell_size + header_height)), "#f2f2f2")
    draw = ImageDraw.Draw(grid)

    missing_classes: list[int] = []
    for idx, class_id in enumerate(CLASS_IDS):
        class_rows = train_df[
            (train_df["class_id"] == class_id)
            & (train_df["annotation_present"])
            & (train_df["image_ok"])
        ].sort_values("filename")
        row = idx // columns
        col = idx % columns
        x = col * cell_size
        y = row * (cell_size + header_height)
        draw.rectangle([x, y, x + cell_size, y + header_height], fill="#d9edf7")
        draw.text((x + 4, y + 6), f"Class {class_id}", fill="black", font=font)

        if class_rows.empty:
            missing_classes.append(class_id)
            draw.rectangle([x, y + header_height, x + cell_size, y + header_height + cell_size], fill="#fbe9e7")
            draw.text((x + 12, y + header_height + cell_size // 2 - 6), "MISSING", fill="#b71c1c", font=font)
            continue

        sample_path = PROJECT_ROOT / str(class_rows.iloc[0]["relative_path"])
        with Image.open(sample_path) as image:
            thumb = image.convert("RGB")
            thumb.thumbnail((cell_size - 8, cell_size - 8))
            canvas = Image.new("RGB", (cell_size, cell_size), "white")
            paste_x = (cell_size - thumb.width) // 2
            paste_y = (cell_size - thumb.height) // 2
            canvas.paste(thumb, (paste_x, paste_y))
        grid.paste(canvas, (x, y + header_height))

    ensure_parent(output)
    grid.save(output)
    return {
        "path": output.relative_to(PROJECT_ROOT).as_posix(),
        "missing_classes": missing_classes,
    }


def safe_rel(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def build_report(
    inspection: dict,
    validation: dict,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    split_df: pd.DataFrame,
    figures: dict,
) -> str:
    train_class_counts = (
        train_df[(train_df["annotation_present"]) & (train_df["image_ok"])].groupby("class_id").size().reindex(CLASS_IDS, fill_value=0)
    )
    split_totals = split_df.groupby("split").size().to_dict()
    unresolved = validation.get("not_completed", [])
    unresolved_text = "\n".join(f"- {item}" for item in unresolved) if unresolved else "- None"

    table_lines = ["| Class ID | Train Images |", "|---:|---:|"]
    for class_id, count in train_class_counts.items():
        table_lines.append(f"| {int(class_id)} | {int(count)} |")

    report = f"""# DATASET REPORT - PHASE 3 (GTSRB)

Generated at (UTC): {datetime.now(timezone.utc).isoformat()}

## 1) Data source

- Official benchmark page: https://benchmark.ini.rub.de/gtsrb_dataset.html
- Official archive: https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html
- Archive integrity manifest: `data/manifests/gtsrb_archives.json`

## 2) Usage conditions verified

- Source statement recorded in `reports/DATA_SOURCE_REVIEW.md`.
- Working scope: local academic research and experimentation only.
- Redistribution rights for raw images are NOT confirmed.
- Raw images are kept out of Git by `.gitignore` (`data/raw/gtsrb/`).

## 3) Total images

- Official training images detected: {int(train_df[(train_df['annotation_present'])].shape[0])}
- Official test images detected: {int(test_df[(test_df['annotation_present'])].shape[0])}

## 4) Images per class (43 classes)

{chr(10).join(table_lines)}

## 5) Corrupted/unreadable images

- Training unreadable images: {inspection['train']['errors']['unreadable_images']}
- Test unreadable images: {inspection['test']['errors']['unreadable_images']}

## 6) Duplicate image check (SHA-256)

- Duplicate groups total: {validation['duplicate_summary']['total_groups']}
- Duplicate images total: {validation['duplicate_summary']['total_images']}
- Cross-source duplicate groups (train vs test): {validation['duplicate_summary']['cross_source_groups']}
- Cross-source duplicate images: {validation['duplicate_summary']['cross_source_images']}

## 7) Size and aspect statistics

- Training width range: {inspection['train']['dimensions']['min_width']} .. {inspection['train']['dimensions']['max_width']}
- Training height range: {inspection['train']['dimensions']['min_height']} .. {inspection['train']['dimensions']['max_height']}
- Test width range: {inspection['test']['dimensions']['min_width']} .. {inspection['test']['dimensions']['max_width']}
- Test height range: {inspection['test']['dimensions']['min_height']} .. {inspection['test']['dimensions']['max_height']}

## 8) Label and annotation validation

- Missing annotation CSV files in training classes: {inspection['train']['errors']['missing_annotation_csv']}
- Missing training images referenced by CSV: {inspection['train']['errors']['missing_image_from_annotation']}
- Unlabeled training images: {inspection['train']['errors']['unlabeled_images']}
- Training class-id mismatches: {inspection['train']['errors']['class_id_mismatch']}
- Training shape mismatches: {inspection['train']['errors']['shape_mismatch']}
- Missing test images referenced by GT file: {inspection['test']['errors']['missing_image_from_annotation']}
- Unlabeled test images: {inspection['test']['errors']['unlabeled_images']}
- Test shape mismatches: {inspection['test']['errors']['shape_mismatch']}

## 9) Track ID check and leakage prevention

- Track parsing failures in training filenames: {inspection['train']['errors']['invalid_filename_pattern']}
- Track groups used for splitting: {validation['track_split']['track_groups']}
- Leakage by track across splits: {validation['track_split']['leakage_tracks']}
- Cross-split duplicate hashes: {validation['track_split']['cross_split_duplicate_hashes']}

## 10) Train / Validation / Robustness split

- Split policy: grouped by `(class_id, track_id)` with seed=42.
- Train images: {int(split_totals.get('train', 0))}
- Validation images: {int(split_totals.get('validation', 0))}
- Robustness images: {int(split_totals.get('robustness', 0))}
- Split CSV: `data/processed/gtsrb43_track_split_seed42.csv`

## 11) Official test status

- Official test remains separate and is not used for training or split generation.

## 12) Open issues

{unresolved_text}

## 13) EDA figures

- Class distribution: `{figures['class_distribution']}`
- Size distribution (width): `{figures['width_distribution']}`
- Size distribution (height): `{figures['height_distribution']}`
- Aspect ratio distribution: `{figures['aspect_ratio_distribution']}`
- Split distribution: `{figures['split_distribution']}`
- 43-class sample grid: `{figures['sample_grid']}`

## 14) Readiness for Phase 4 (HOG + LinearSVC)

- Ready if open issues section is empty.
- If `NOT COMPLETED` remains, resolve those items before model training.
"""
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=PROJECT_ROOT / "data" / "manifests")
    parser.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--figures-dir", type=Path, default=PROJECT_ROOT / "reports" / "figures")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "reports" / "DATASET_REPORT.md")
    args = parser.parse_args(argv)

    manifest_dir = args.manifest_dir.resolve()
    processed_dir = args.processed_dir.resolve()
    figures_dir = args.figures_dir.resolve()

    train_inventory = manifest_dir / "gtsrb_train_inventory.csv"
    test_inventory = manifest_dir / "gtsrb_test_inventory.csv"
    inspection_json = manifest_dir / "gtsrb_inspection.json"
    validation_json = manifest_dir / "gtsrb_validation.json"
    split_csv = processed_dir / "gtsrb43_track_split_seed42.csv"
    if not all(path.exists() for path in [train_inventory, test_inventory, inspection_json, validation_json, split_csv]):
        raise FileNotFoundError("Missing manifest files. Run inspect_gtsrb.py and validate_gtsrb.py first.")

    train_df = load_csv(train_inventory)
    test_df = load_csv(test_inventory)
    split_df = pd.read_csv(split_csv)
    inspection = json.loads(inspection_json.read_text(encoding="utf-8"))
    validation = json.loads(validation_json.read_text(encoding="utf-8"))

    class_counts = (
        train_df[(train_df["annotation_present"]) & (train_df["image_ok"])].groupby("class_id").size().reindex(CLASS_IDS, fill_value=0)
    )
    draw_bar_chart(
        labels=[str(class_id) for class_id in CLASS_IDS],
        values=[int(class_counts.loc[class_id]) for class_id in CLASS_IDS],
        title="GTSRB Train Class Distribution (43 classes)",
        output=figures_dir / "gtsrb_class_distribution.png",
        y_axis="Images",
    )

    valid_train = train_df[(train_df["image_ok"]) & (train_df["actual_width"] > 0) & (train_df["actual_height"] > 0)]
    draw_histogram(
        values=valid_train["actual_width"].to_numpy(dtype=float),
        bins=20,
        title="GTSRB Width Distribution",
        output=figures_dir / "gtsrb_width_distribution.png",
        x_label="Width",
    )
    draw_histogram(
        values=valid_train["actual_height"].to_numpy(dtype=float),
        bins=20,
        title="GTSRB Height Distribution",
        output=figures_dir / "gtsrb_height_distribution.png",
        x_label="Height",
    )
    aspect = valid_train["actual_width"].to_numpy(dtype=float) / valid_train["actual_height"].to_numpy(dtype=float)
    draw_histogram(
        values=aspect,
        bins=20,
        title="GTSRB Aspect Ratio Distribution",
        output=figures_dir / "gtsrb_aspect_ratio_distribution.png",
        x_label="Aspect ratio",
    )

    split_counts = split_df.groupby("split").size().reindex(["train", "validation", "robustness"], fill_value=0)
    draw_bar_chart(
        labels=[str(name) for name in split_counts.index],
        values=[int(value) for value in split_counts.values],
        title="Track-grouped split distribution",
        output=figures_dir / "gtsrb_split_distribution.png",
        y_axis="Images",
    )

    sample_meta = create_sample_grid(train_df, figures_dir / "gtsrb_sample_images.png")

    figures = {
        "class_distribution": safe_rel(figures_dir / "gtsrb_class_distribution.png"),
        "width_distribution": safe_rel(figures_dir / "gtsrb_width_distribution.png"),
        "height_distribution": safe_rel(figures_dir / "gtsrb_height_distribution.png"),
        "aspect_ratio_distribution": safe_rel(figures_dir / "gtsrb_aspect_ratio_distribution.png"),
        "split_distribution": safe_rel(figures_dir / "gtsrb_split_distribution.png"),
        "sample_grid": sample_meta["path"],
    }

    eda_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": "gtsrb43",
        "figures": figures,
        "missing_classes_in_sample_grid": sample_meta["missing_classes"],
        "train_class_counts": {int(class_id): int(class_counts.loc[class_id]) for class_id in CLASS_IDS},
        "split_counts": {str(name): int(value) for name, value in split_counts.items()},
    }

    eda_json = manifest_dir / "gtsrb_eda_summary.json"
    ensure_parent(eda_json)
    eda_json.write_text(json.dumps(eda_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report_text = build_report(inspection, validation, train_df, test_df, split_df, figures)
    ensure_parent(args.report)
    args.report.write_text(report_text, encoding="utf-8")

    print(f"EDA summary: {eda_json}", flush=True)
    print(f"Dataset report: {args.report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

