"""Audit and decontaminate cross-source SHA-256 duplicates between GTSRB train and official test."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def as_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def load_inventory(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        dtype={
            "class_id": "Int64",
            "track_id": "string",
            "frame_id": "Int64",
            "sha256": "string",
            "relative_path": "string",
            "annotation_present": "string",
            "image_ok": "string",
        },
    )
    frame["annotation_present"] = as_bool(frame["annotation_present"])
    frame["image_ok"] = as_bool(frame["image_ok"])
    frame["sha256"] = frame["sha256"].fillna("")
    frame["relative_path"] = frame["relative_path"].fillna("")
    frame["track_id"] = frame["track_id"].fillna("")
    return frame


def load_split(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        dtype={
            "class_id": "Int64",
            "track_id": "string",
            "frame_id": "Int64",
            "sha256": "string",
            "relative_path": "string",
            "split": "string",
        },
    )
    frame["sha256"] = frame["sha256"].fillna("")
    frame["relative_path"] = frame["relative_path"].fillna("")
    frame["track_id"] = frame["track_id"].fillna("")
    frame["split"] = frame["split"].fillna("")
    return frame


def rel_posix(path: Path) -> str:
    return path.as_posix()


def class_or_none(value: object) -> int | None:
    if pd.isna(value):
        return None
    return int(value)


def str_or_none(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text if text != "" else None


def build_pair_records(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    combined = pd.concat(
        [
            train_df.assign(source_set="official_train"),
            test_df.assign(source_set="official_test"),
        ],
        ignore_index=True,
    )
    combined = combined[(combined["annotation_present"]) & (combined["image_ok"]) & (combined["sha256"] != "")]

    records: list[dict] = []
    errors: list[str] = []
    for sha256, group in combined.groupby("sha256", dropna=False):
        source_count = group["source_set"].nunique()
        if source_count < 2:
            continue
        train_rows = group[group["source_set"] == "official_train"]
        test_rows = group[group["source_set"] == "official_test"]

        for _, train_row in train_rows.iterrows():
            train_path = PROJECT_ROOT / str(train_row["relative_path"])
            if not train_path.is_file():
                errors.append(f"Missing train file: {train_path}")
                continue
            train_bytes = train_path.read_bytes()
            train_size = train_path.stat().st_size

            for _, test_row in test_rows.iterrows():
                test_path = PROJECT_ROOT / str(test_row["relative_path"])
                if not test_path.is_file():
                    errors.append(f"Missing test file: {test_path}")
                    continue
                test_bytes = test_path.read_bytes()
                test_size = test_path.stat().st_size

                records.append(
                    {
                        "sha256": str(sha256),
                        "train_path": rel_posix(Path(str(train_row["relative_path"]))),
                        "test_path": rel_posix(Path(str(test_row["relative_path"]))),
                        "train_class_id": class_or_none(train_row["class_id"]),
                        "test_class_id": class_or_none(test_row["class_id"]),
                        "train_track_id": str_or_none(train_row["track_id"]),
                        "test_track_id": str_or_none(test_row["track_id"]),
                        "train_frame_id": class_or_none(train_row["frame_id"]),
                        "test_frame_id": class_or_none(test_row["frame_id"]),
                        "train_file_size_bytes": int(train_size),
                        "test_file_size_bytes": int(test_size),
                        "bytes_identical": bool(train_bytes == test_bytes),
                        "class_id_match": class_or_none(train_row["class_id"]) == class_or_none(test_row["class_id"]),
                    }
                )

    frame = pd.DataFrame(records)
    if frame.empty:
        return frame, errors
    frame = frame.sort_values(["sha256", "train_path", "test_path"]).reset_index(drop=True)
    return frame, errors


def leakage_by_track(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        frame.groupby(["class_id", "track_id"], dropna=False)["split"]
        .nunique()
        .reset_index(name="split_count")
    )
    return grouped[grouped["split_count"] > 1].sort_values(["class_id", "track_id"])


def cross_split_duplicate_hashes(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        frame[frame["sha256"] != ""].groupby("sha256", dropna=False)["split"].nunique().reset_index(name="split_count")
    )
    return grouped[grouped["split_count"] > 1].sort_values(["sha256"])


def class_count_delta(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    class_ids = sorted({int(x) for x in before["class_id"].dropna().unique().tolist()})
    before_count = before.groupby("class_id").size()
    after_count = after.groupby("class_id").size()

    rows = []
    for class_id in class_ids:
        b = int(before_count.get(class_id, 0))
        a = int(after_count.get(class_id, 0))
        rows.append(
            {
                "class_id": class_id,
                "before_count": b,
                "after_count": a,
                "removed_count": b - a,
            }
        )
    return pd.DataFrame(rows)


def split_count_delta(before: pd.DataFrame, after: pd.DataFrame) -> list[dict]:
    split_names = sorted(set(before["split"].dropna().tolist()) | set(after["split"].dropna().tolist()))
    before_count = before.groupby("split").size()
    after_count = after.groupby("split").size()

    rows: list[dict] = []
    for split_name in split_names:
        b = int(before_count.get(split_name, 0))
        a = int(after_count.get(split_name, 0))
        rows.append(
            {
                "split": split_name,
                "before_count": b,
                "after_count": a,
                "removed_count": b - a,
            }
        )
    return rows


def run(args: argparse.Namespace) -> int:
    train_df = load_inventory(args.train_inventory)
    test_df = load_inventory(args.test_inventory)
    split_df = load_split(args.split_csv)

    pair_df, read_errors = build_pair_records(train_df, test_df)

    pair_csv = args.output_dir / "gtsrb_train_test_duplicate_pairs.csv"
    pair_csv.parent.mkdir(parents=True, exist_ok=True)
    if not pair_df.empty:
        pair_df.to_csv(pair_csv, index=False)
    else:
        pd.DataFrame(
            columns=[
                "sha256",
                "train_path",
                "test_path",
                "train_class_id",
                "test_class_id",
                "train_track_id",
                "test_track_id",
                "train_frame_id",
                "test_frame_id",
                "train_file_size_bytes",
                "test_file_size_bytes",
                "bytes_identical",
                "class_id_match",
            ]
        ).to_csv(pair_csv, index=False)

    duplicate_train_paths = set(pair_df["train_path"].tolist())
    duplicate_hashes = set(pair_df["sha256"].tolist())

    split_hit = split_df[split_df["relative_path"].isin(duplicate_train_paths)].copy()
    split_hit_path_nunique = (
        split_hit.groupby("relative_path")["split"].nunique().reset_index(name="split_count") if not split_hit.empty else pd.DataFrame(columns=["relative_path", "split_count"])
    )
    duplicate_train_multi_split = split_hit_path_nunique[split_hit_path_nunique["split_count"] > 1]

    inconsistent_class = pair_df[~pair_df["class_id_match"]].copy() if not pair_df.empty else pd.DataFrame()
    inconsistent_bytes = pair_df[~pair_df["bytes_identical"]].copy() if not pair_df.empty else pd.DataFrame()

    pre_leakage_tracks = leakage_by_track(split_df)
    pre_cross_split_hashes = cross_split_duplicate_hashes(split_df)

    # Decontamination (exclude duplicate train images from all internal development splits)
    decontaminated_df = split_df[~split_df["relative_path"].isin(duplicate_train_paths)].copy()

    args.decontaminated_split.parent.mkdir(parents=True, exist_ok=True)
    decontaminated_df.to_csv(args.decontaminated_split, index=False)

    post_leakage_tracks = leakage_by_track(decontaminated_df)
    post_cross_split_hashes = cross_split_duplicate_hashes(decontaminated_df)

    # Ensure no overlap with official test hashes after decontamination
    test_sha = set(
        test_df[
            (test_df["annotation_present"]) & (test_df["image_ok"]) & (test_df["sha256"] != "")
        ]["sha256"].tolist()
    )
    post_overlap_sha = sorted(set(decontaminated_df["sha256"]) & test_sha)

    # Ensure one sample belongs to one split
    sample_split_nunique = (
        decontaminated_df.groupby("relative_path")["split"].nunique().reset_index(name="split_count")
    )
    sample_multi_split = sample_split_nunique[sample_split_nunique["split_count"] > 1]

    # Count deltas
    class_delta_df = class_count_delta(split_df, decontaminated_df)
    split_delta_rows = split_count_delta(split_df, decontaminated_df)

    class_delta_csv = args.output_dir / "gtsrb_split_class_counts_before_after_decontamination.csv"
    class_delta_df.to_csv(class_delta_csv, index=False)

    split_delta_csv = args.output_dir / "gtsrb_split_counts_before_after_decontamination.csv"
    pd.DataFrame(split_delta_rows).to_csv(split_delta_csv, index=False)

    not_completed: list[str] = []
    if read_errors:
        not_completed.append("NOT COMPLETED: Missing files detected while verifying duplicate pairs.")
    if not inconsistent_class.empty:
        not_completed.append("NOT COMPLETED: Class mismatch detected between train and official test duplicate pairs.")
    if not inconsistent_bytes.empty:
        not_completed.append("NOT COMPLETED: Byte mismatch detected despite SHA collision expectation.")
    if not duplicate_train_multi_split.empty:
        not_completed.append("NOT COMPLETED: At least one duplicated train path is assigned to multiple internal splits.")
    if len(post_overlap_sha) > 0:
        not_completed.append("NOT COMPLETED: Decontaminated split still overlaps official test by SHA-256.")
    if not post_leakage_tracks.empty:
        not_completed.append("NOT COMPLETED: Track leakage exists after decontamination.")
    if not sample_multi_split.empty:
        not_completed.append("NOT COMPLETED: A sample belongs to multiple splits after decontamination.")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": "gtsrb43",
        "seed": args.seed,
        "input_files": {
            "train_inventory": rel_posix(args.train_inventory.relative_to(PROJECT_ROOT)),
            "test_inventory": rel_posix(args.test_inventory.relative_to(PROJECT_ROOT)),
            "split_csv": rel_posix(args.split_csv.relative_to(PROJECT_ROOT)),
        },
        "output_files": {
            "duplicate_pairs_csv": rel_posix(pair_csv.relative_to(PROJECT_ROOT)),
            "decontaminated_split_csv": rel_posix(args.decontaminated_split.relative_to(PROJECT_ROOT)),
            "class_delta_csv": rel_posix(class_delta_csv.relative_to(PROJECT_ROOT)),
            "split_delta_csv": rel_posix(split_delta_csv.relative_to(PROJECT_ROOT)),
        },
        "initial_duplicate_summary": {
            "cross_source_groups": int(pair_df["sha256"].nunique()) if not pair_df.empty else 0,
            "cross_source_pairs": int(len(pair_df)),
            "cross_source_images": int(len(pair_df) * 2),
            "all_duplicate_train_paths": sorted(duplicate_train_paths),
            "all_duplicate_hashes": sorted(duplicate_hashes),
        },
        "duplicate_pairs": pair_df.to_dict(orient="records"),
        "verification": {
            "all_pairs_bytes_identical": bool(pair_df["bytes_identical"].all()) if not pair_df.empty else True,
            "all_pairs_class_match": bool(pair_df["class_id_match"].all()) if not pair_df.empty else True,
            "inconsistent_class_rows": inconsistent_class.to_dict(orient="records"),
            "inconsistent_byte_rows": inconsistent_bytes.to_dict(orient="records"),
            "read_errors": read_errors,
            "test_track_id_available": bool(
                test_df[(test_df["track_id"].astype(str).str.strip() != "")].shape[0] > 0
            ),
            "note": "Official test inventory does not include reliable track_id metadata for linking physical sign tracks.",
        },
        "split_checks_before": {
            "duplicate_train_paths_split_distribution": split_hit.groupby("split").size().to_dict(),
            "duplicate_train_paths_with_multiple_splits": duplicate_train_multi_split.to_dict(orient="records"),
            "track_leakage_groups": int(pre_leakage_tracks.shape[0]),
            "cross_split_duplicate_hashes": int(pre_cross_split_hashes.shape[0]),
        },
        "decontamination_action": {
            "applied": True,
            "policy": "Exclude exact duplicate train images (SHA-256 overlap with official test) from all internal development splits without changing raw data.",
            "isolated_train_paths": sorted(duplicate_train_paths),
            "isolated_count": int(len(duplicate_train_paths)),
        },
        "split_checks_after": {
            "samples_total": int(decontaminated_df.shape[0]),
            "track_leakage_groups": int(post_leakage_tracks.shape[0]),
            "cross_split_duplicate_hashes": int(post_cross_split_hashes.shape[0]),
            "post_overlap_sha_count": int(len(post_overlap_sha)),
            "post_overlap_sha": post_overlap_sha,
            "samples_in_multiple_splits": int(sample_multi_split.shape[0]),
            "sample_multi_split_examples": sample_multi_split.head(20).to_dict(orient="records"),
            "split_counts_before_after": split_delta_rows,
        },
        "class_counts_before_after": class_delta_df.to_dict(orient="records"),
        "official_test_integrity": {
            "official_test_rows": int(test_df.shape[0]),
            "official_test_was_modified": False,
            "note": "Script performs read-only checks on official test inventory and image files.",
        },
        "not_completed": not_completed,
    }

    args.audit_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.audit_manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Duplicate pairs: {pair_csv}")
    print(f"Decontaminated split: {args.decontaminated_split}")
    print(f"Audit manifest: {args.audit_manifest}")
    if not_completed:
        print("NOT COMPLETED items:")
        for item in not_completed:
            print(f"- {item}")

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-inventory",
        type=Path,
        default=PROJECT_ROOT / "data" / "manifests" / "gtsrb_train_inventory.csv",
    )
    parser.add_argument(
        "--test-inventory",
        type=Path,
        default=PROJECT_ROOT / "data" / "manifests" / "gtsrb_test_inventory.csv",
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "gtsrb43_track_split_seed42.csv",
    )
    parser.add_argument(
        "--decontaminated-split",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "gtsrb43_track_split_seed42_decontaminated.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "manifests",
    )
    parser.add_argument(
        "--audit-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "manifests" / "gtsrb_duplicate_audit.json",
    )
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)

    for path in [args.train_inventory, args.test_inventory, args.split_csv]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing required input: {path}")

    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
