"""Validate GTSRB inventory, detect duplicates, and build leakage-aware track split."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_RATIOS = {"train": 0.8, "validation": 0.1, "robustness": 0.1}
SPLIT_ORDER = ("train", "validation", "robustness")


def load_inventory(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"class_id": "Int64", "track_id": "string", "sha256": "string"})
    frame["annotation_present"] = (
        frame["annotation_present"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    )
    frame["image_ok"] = frame["image_ok"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    frame["track_id"] = frame["track_id"].fillna("")
    frame["sha256"] = frame["sha256"].fillna("")
    return frame


def duplicate_summary(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    combined = pd.concat(
        [
            train_df.assign(source_set="official_train"),
            test_df.assign(source_set="official_test"),
        ],
        ignore_index=True,
    )
    valid = combined[(combined["image_ok"]) & (combined["sha256"] != "")]
    groups = valid.groupby("sha256", dropna=False)
    duplicate_groups = groups.filter(lambda g: len(g) > 1)

    result = {
        "total_groups": 0,
        "total_images": 0,
        "cross_source_groups": 0,
        "cross_source_images": 0,
        "train_only_groups": 0,
        "test_only_groups": 0,
        "examples": [],
    }
    if duplicate_groups.empty:
        return result

    grouped = duplicate_groups.groupby("sha256", dropna=False)
    result["total_groups"] = int(grouped.ngroups)
    result["total_images"] = int(len(duplicate_groups))

    for sha256, group in grouped:
        source_count = group["source_set"].nunique()
        if source_count > 1:
            result["cross_source_groups"] += 1
            result["cross_source_images"] += int(len(group))
        else:
            source_name = group["source_set"].iloc[0]
            if source_name == "official_train":
                result["train_only_groups"] += 1
            else:
                result["test_only_groups"] += 1
        if len(result["examples"]) < 20:
            result["examples"].append(
                {
                    "sha256": sha256,
                    "count": int(len(group)),
                    "sources": sorted(group["source_set"].unique().tolist()),
                    "files": sorted(group["relative_path"].tolist())[:8],
                }
            )
    return result


def assign_tracks_for_class(class_frame: pd.DataFrame, class_id: int, seed: int) -> dict[str, str]:
    track_counts = (
        class_frame.groupby("track_id", dropna=False)
        .size()
        .reset_index(name="image_count")
    )
    tracks = track_counts.to_dict(orient="records")
    random.Random(seed + class_id).shuffle(tracks)
    total_images = int(track_counts["image_count"].sum())
    assigned: dict[str, str] = {}
    split_images = defaultdict(int)

    bootstrap_targets = ["train", "validation", "robustness"]
    for split_name, item in zip(bootstrap_targets, tracks):
        track_id = str(item["track_id"])
        assigned[track_id] = split_name
        split_images[split_name] += int(item["image_count"])

    for item in tracks[len(assigned) :]:
        track_id = str(item["track_id"])
        image_count = int(item["image_count"])
        deficits = {
            split: TARGET_RATIOS[split] * total_images - split_images[split]
            for split in SPLIT_ORDER
        }
        split_choice = max(
            SPLIT_ORDER,
            key=lambda split: (deficits[split], -split_images[split]),
        )
        assigned[track_id] = split_choice
        split_images[split_choice] += image_count

    return assigned


def build_track_split(train_df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, dict]:
    usable = train_df[
        (train_df["annotation_present"])
        & (train_df["image_ok"])
        & (train_df["class_id"].notna())
        & (train_df["track_id"] != "")
    ].copy()

    missing_track_rows = int(
        train_df[
            (train_df["annotation_present"])
            & (train_df["image_ok"])
            & (train_df["class_id"].notna())
            & (train_df["track_id"] == "")
        ].shape[0]
    )
    if missing_track_rows > 0:
        raise ValueError(f"Cannot build track split: {missing_track_rows} images have missing track_id")

    track_assignment: dict[tuple[int, str], str] = {}
    for class_id, class_frame in usable.groupby("class_id", sort=True):
        class_id_int = int(class_id)
        class_tracks = assign_tracks_for_class(class_frame, class_id_int, seed)
        for track_id, split_name in class_tracks.items():
            track_assignment[(class_id_int, track_id)] = split_name

    usable["split"] = usable.apply(
        lambda row: track_assignment[(int(row["class_id"]), str(row["track_id"]))],
        axis=1,
    )

    leakage_tracks = (
        usable.groupby(["class_id", "track_id"]) ["split"].nunique().reset_index(name="split_count")
    )
    leakage_tracks = leakage_tracks[leakage_tracks["split_count"] > 1]

    hash_split_count = (
        usable[usable["sha256"] != ""]
        .groupby("sha256")["split"]
        .nunique()
        .reset_index(name="split_count")
    )
    cross_split_hashes = hash_split_count[hash_split_count["split_count"] > 1]

    split_stats = (
        usable.groupby(["split", "class_id"])  # type: ignore[arg-type]
        .size()
        .reset_index(name="image_count")
        .sort_values(["split", "class_id"])
    )
    split_totals = (
        usable.groupby("split")
        .size()
        .reset_index(name="image_count")
        .sort_values("split")
    )

    summary = {
        "seed": seed,
        "train_images_usable": int(usable.shape[0]),
        "track_groups": int(usable.groupby(["class_id", "track_id"]).ngroups),
        "split_totals": {
            row["split"]: int(row["image_count"])
            for row in split_totals.to_dict(orient="records")
        },
        "leakage_tracks": int(leakage_tracks.shape[0]),
        "cross_split_duplicate_hashes": int(cross_split_hashes.shape[0]),
    }

    return usable, {"summary": summary, "split_stats": split_stats, "leakage_tracks": leakage_tracks, "cross_split_hashes": cross_split_hashes}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=PROJECT_ROOT / "data" / "manifests")
    parser.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    manifest_dir = args.manifest_dir.resolve()
    processed_dir = args.processed_dir.resolve()

    train_csv = manifest_dir / "gtsrb_train_inventory.csv"
    test_csv = manifest_dir / "gtsrb_test_inventory.csv"
    if not train_csv.is_file() or not test_csv.is_file():
        raise FileNotFoundError("Missing inventory CSV. Run scripts/inspect_gtsrb.py first.")

    train_df = load_inventory(train_csv)
    test_df = load_inventory(test_csv)

    train_annotated = train_df[train_df["annotation_present"]]
    test_annotated = test_df[test_df["annotation_present"]]

    duplicates = duplicate_summary(train_annotated, test_annotated)
    split_df, split_meta = build_track_split(train_annotated, seed=args.seed)

    split_output = processed_dir / "gtsrb43_track_split_seed42.csv"
    split_stats_output = manifest_dir / "gtsrb_split_summary.csv"
    validation_output = manifest_dir / "gtsrb_validation.json"

    processed_dir.mkdir(parents=True, exist_ok=True)
    split_df[
        [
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
        ]
    ].to_csv(split_output, index=False)
    split_meta["split_stats"].to_csv(split_stats_output, index=False)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": "gtsrb43",
        "seed": args.seed,
        "official_train_annotated_images": int(train_annotated.shape[0]),
        "official_test_annotated_images": int(test_annotated.shape[0]),
        "duplicate_summary": duplicates,
        "track_split": split_meta["summary"],
        "official_test_policy": "Official test remains separate and is not included in train/validation/robustness split.",
        "not_completed": [],
    }

    if duplicates["cross_source_groups"] > 0:
        payload["not_completed"].append(
            f"NOT COMPLETED: Official train/test contain {duplicates['cross_source_groups']} duplicate-hash groups; keep this caveat in evaluation."
        )
    if split_meta["summary"]["leakage_tracks"] > 0:
        payload["not_completed"].append("Track leakage detected in split assignment.")
    if split_meta["summary"]["cross_split_duplicate_hashes"] > 0:
        payload["not_completed"].append("Cross-split duplicate hashes detected.")

    if not split_meta["leakage_tracks"].empty:
        payload["leakage_track_examples"] = split_meta["leakage_tracks"].head(20).to_dict(orient="records")
    if not split_meta["cross_split_hashes"].empty:
        payload["cross_split_hash_examples"] = split_meta["cross_split_hashes"].head(20).to_dict(orient="records")

    write_json(validation_output, payload)

    print(f"Split file: {split_output}", flush=True)
    print(f"Split summary: {split_stats_output}", flush=True)
    print(f"Validation summary: {validation_output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



