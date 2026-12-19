"""Validate and unpack the three official GTSRB archives without overwriting data."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import sys
import zipfile
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_BASE = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"


@dataclass(frozen=True)
class ArchiveSpec:
    filename: str
    prefix: str
    output: str
    expected_bytes: int


# Content lengths were read from the official archive HTTP response on 18/12/2026.
ARCHIVES = (
    ArchiveSpec(
        "GTSRB_Final_Training_Images.zip",
        "GTSRB/Final_Training/Images/",
        "GTSRB_Final_Training_Images",
        276_294_756,
    ),
    ArchiveSpec(
        "GTSRB_Final_Test_Images.zip",
        "GTSRB/Final_Test/Images/",
        "GTSRB_Final_Test_Images",
        88_978_620,
    ),
    ArchiveSpec("GTSRB_Final_Test_GT.zip", "", "", 99_620),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def crc32_file(path: Path) -> int:
    checksum = 0
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum = zlib.crc32(chunk, checksum)
    return checksum & 0xFFFFFFFF


def checked_member_path(name: str) -> PurePosixPath:
    """Reject paths that could escape the destination on Windows or POSIX."""
    path = PurePosixPath(name)
    if (
        not name
        or "\\" in name
        or path.is_absolute()
        or ".." in path.parts
        or any(":" in part for part in path.parts)
    ):
        raise ValueError(f"Unsafe ZIP member: {name!r}")
    return path


def destination_for(spec: ArchiveSpec, name: str) -> Path:
    member = checked_member_path(name)
    if spec.prefix and name.startswith(spec.prefix):
        relative = PurePosixPath(name[len(spec.prefix) :])
        return Path(spec.output, *relative.parts)
    if not spec.prefix and name == "GT-final_test.csv":
        return Path(name)
    # Preserve the publisher's auxiliary files without mixing the archives.
    return Path("_archive_metadata", Path(spec.filename).stem, *member.parts)


def inspect_archive(path: Path, spec: ArchiveSpec) -> tuple[dict, list[tuple[str, Path]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing archive: {path}")
    size = path.stat().st_size
    if size != spec.expected_bytes:
        raise ValueError(f"Incomplete/unexpected archive size for {path.name}: {size}")
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Not a complete ZIP archive: {path}")

    destinations: list[tuple[str, Path]] = []
    seen: set[str] = set()
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        total_size = sum(info.file_size for info in entries)
        if total_size > 10 * 1024**3:
            raise ValueError(f"Unexpected uncompressed archive size: {total_size}")
        for info in entries:
            checked_member_path(info.filename)
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"ZIP symlink is not allowed: {info.filename}")
            if info.is_dir():
                continue
            destination = destination_for(spec, info.filename)
            key = str(destination).replace("\\", "/").casefold()
            if key in seen:
                raise ValueError(f"Duplicate ZIP destination: {destination}")
            seen.add(key)
            destinations.append((info.filename, destination))
        print(f"Checking CRC: {path.name} ({len(destinations)} files)", flush=True)
        bad_member = archive.testzip()
        if bad_member:
            raise ValueError(f"ZIP CRC failed: {path.name} / {bad_member}")

    if spec.prefix and not any(name.startswith(spec.prefix) for name, _ in destinations):
        raise ValueError(f"Missing expected prefix in {path.name}: {spec.prefix}")
    if not spec.prefix and not any(name == "GT-final_test.csv" for name, _ in destinations):
        raise ValueError("Missing official test ground-truth CSV")
    return (
        {
            "filename": spec.filename,
            "source_url": ARCHIVE_BASE + spec.filename,
            "bytes": size,
            "sha256": sha256_file(path),
            "local_file_modified_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
            "zip_crc_checked": True,
            "uncompressed_bytes": total_size,
            "files": len(destinations),
        },
        destinations,
    )


def extract_archive(path: Path, root: Path, spec: ArchiveSpec, members: list[tuple[str, Path]]) -> None:
    root = root.resolve()
    with zipfile.ZipFile(path) as archive:
        for index, (member_name, relative) in enumerate(members, 1):
            destination = root / relative
            if not destination.resolve().is_relative_to(root):
                raise ValueError(f"Destination escapes data root: {destination}")
            info = archive.getinfo(member_name)
            if destination.exists():
                if (
                    not destination.is_file()
                    or destination.stat().st_size != info.file_size
                    or crc32_file(destination) != info.CRC
                ):
                    raise FileExistsError(f"Existing file differs; not overwriting: {destination}")
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            if index % 5000 == 0:
                print(f"Extracted/checked {index}/{len(members)} from {spec.filename}", flush=True)


def write_provenance(path: Path, records: list[dict]) -> None:
    payload = {
        "dataset_id": "gtsrb43",
        "source_page": "https://benchmark.ini.rub.de/gtsrb_dataset.html",
        "archive_page": ARCHIVE_BASE + "published-archive.html",
        "hash_note": "SHA-256 was computed locally; it is not an official publisher checksum. File time is local metadata, not proof of retrieval time.",
        "archives": records,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != payload:
            raise FileExistsError(f"Existing provenance differs; not overwriting: {path}")
        return
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(payload, output, ensure_ascii=False, indent=2)
        output.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "raw" / "gtsrb")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "manifests" / "gtsrb_archives.json")
    parser.add_argument("--check-only", action="store_true", help="Validate ZIPs and hashes without extracting")
    args = parser.parse_args(argv)

    root = args.data_root.resolve()
    inspected = []
    all_targets: set[str] = set()
    for spec in ARCHIVES:
        path = root / "archives" / spec.filename
        record, members = inspect_archive(path, spec)
        for _, destination in members:
            key = str(destination).replace("\\", "/").casefold()
            if key in all_targets:
                raise ValueError(f"Archives contain a conflicting destination: {destination}")
            all_targets.add(key)
        inspected.append((spec, path, record, members))
        print(f"Validated {spec.filename}: bytes={record['bytes']} sha256={record['sha256']}", flush=True)

    if args.check_only:
        return 0
    needed = sum(record["uncompressed_bytes"] for _, _, record, _ in inspected)
    if shutil.disk_usage(root).free < needed + 100 * 1024**2:
        raise OSError("Insufficient disk space for safe extraction")
    for spec, path, _, members in inspected:
        print(f"Extracting {spec.filename} without overwriting existing files", flush=True)
        extract_archive(path, root, spec, members)
    write_provenance(args.manifest, [record for _, _, record, _ in inspected])
    print(f"Provenance: {args.manifest}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
