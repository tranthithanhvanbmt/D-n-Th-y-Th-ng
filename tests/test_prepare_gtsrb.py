"""Focused checks for archive path safety and preservation of existing files."""

import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.prepare_gtsrb import ArchiveSpec, checked_member_path, destination_for, extract_archive


class ArchiveSafetyTests(unittest.TestCase):
    def test_rejects_paths_that_escape_or_use_windows_drive_syntax(self):
        for name in ("../outside.ppm", "/absolute.ppm", "C:/outside.ppm", "a\\..\\outside.ppm"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                checked_member_path(name)

    def test_maps_official_training_member_to_its_own_namespace(self):
        spec = ArchiveSpec("train.zip", "GTSRB/Final_Training/Images/", "train", 0)
        self.assertEqual(
            destination_for(spec, "GTSRB/Final_Training/Images/00000/00001_00002.ppm"),
            Path("train/00000/00001_00002.ppm"),
        )

    def test_extract_never_overwrites_a_different_existing_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive_path = root / "fixture.zip"
            spec = ArchiveSpec("fixture.zip", "images/", "train", 0)
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("images/a.ppm", b"new data")
            destination = root / "raw" / "train" / "a.ppm"
            destination.parent.mkdir(parents=True)
            destination.write_bytes(b"original data")
            with self.assertRaises(FileExistsError):
                extract_archive(archive_path, root / "raw", spec, [("images/a.ppm", Path("train/a.ppm"))])
            self.assertEqual(destination.read_bytes(), b"original data")

    def test_identical_extracted_file_can_be_checked_again(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive_path = root / "fixture.zip"
            spec = ArchiveSpec("fixture.zip", "images/", "train", 0)
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("images/a.ppm", b"data")
            members = [("images/a.ppm", Path("train/a.ppm"))]
            extract_archive(archive_path, root / "raw", spec, members)
            extract_archive(archive_path, root / "raw", spec, members)
            self.assertEqual((root / "raw" / "train" / "a.ppm").read_bytes(), b"data")


if __name__ == "__main__":
    unittest.main()
