# DATASET REPORT - PHASE 3 + PHASE 3.1 (GTSRB)

Generated at (UTC): 2026-12-18T13:53:44.655465+00:00

## 1) Data source

- Official benchmark page: https://benchmark.ini.rub.de/gtsrb_dataset.html
- Official archive page: https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html
- Archive integrity manifest: `data/manifests/gtsrb_archives.json`

## 2) Usage conditions applied in this project

- Usage scope: local academic research and experimentation for DT10, as confirmed by user.
- Required citation: Stallkamp et al. (IJCNN 2011).
- Raw image redistribution rights are NOT confirmed; raw images are excluded from Git.
- Source review details: `reports/DATA_SOURCE_REVIEW.md`.

## 3) Total images

- Official training images detected: 39209
- Official test images detected: 12630

## 4) Images per class (43 classes, official training)

| Class ID | Train Images |
|---:|---:|
| 0 | 210 |
| 1 | 2220 |
| 2 | 2250 |
| 3 | 1410 |
| 4 | 1980 |
| 5 | 1860 |
| 6 | 420 |
| 7 | 1440 |
| 8 | 1410 |
| 9 | 1470 |
| 10 | 2010 |
| 11 | 1320 |
| 12 | 2100 |
| 13 | 2160 |
| 14 | 780 |
| 15 | 630 |
| 16 | 420 |
| 17 | 1110 |
| 18 | 1200 |
| 19 | 210 |
| 20 | 360 |
| 21 | 330 |
| 22 | 390 |
| 23 | 510 |
| 24 | 270 |
| 25 | 1500 |
| 26 | 600 |
| 27 | 240 |
| 28 | 540 |
| 29 | 270 |
| 30 | 450 |
| 31 | 780 |
| 32 | 240 |
| 33 | 689 |
| 34 | 420 |
| 35 | 1200 |
| 36 | 390 |
| 37 | 210 |
| 38 | 2070 |
| 39 | 300 |
| 40 | 360 |
| 41 | 240 |
| 42 | 240 |

## 5) Corrupted/unreadable images

- Training unreadable images: 0
- Test unreadable images: 0

## 6) Duplicate image check (SHA-256)

- Duplicate groups total (all contexts): 8
- Duplicate images total (all contexts): 16
- Cross-source duplicate groups (train vs test): 8
- Cross-source duplicate images (train + test combined): 16
- Detailed audit and verification: `reports/DUPLICATE_AUDIT_REPORT.md`.

## 7) Size and aspect statistics

- Training width range: 25 .. 243
- Training height range: 25 .. 225
- Test width range: 25 .. 266
- Test height range: 25 .. 232

## 8) Label and annotation validation

- Missing annotation CSV files in training classes: 0
- Missing training images referenced by CSV: 0
- Unlabeled training images: 0
- Training class-id mismatches: 0
- Training shape mismatches: 0
- Missing test images referenced by GT file: 0
- Unlabeled test images: 0
- Test shape mismatches: 0

## 9) Track ID and leakage checks

- Track parsing failures in training filenames: 0
- Track groups used for splitting: 1307
- Leakage by track across internal splits (original split): 0
- Cross-split duplicate hashes (original split): 0
- Official test does not provide reliable track_id metadata for physical-track grouping.

## 10) Internal split for development

- Original split file: `data/processed/gtsrb43_track_split_seed42.csv`
  - Train: 31229
  - Validation: 4140
  - Robustness: 3840
- Decontaminated split file (Phase 3.1): `data/processed/gtsrb43_track_split_seed42_decontaminated.csv`
  - Train: 31221
  - Validation: 4140
  - Robustness: 3840
  - Removed from train due to test-overlap hashes: 8

## 11) Official test status

- Official test remains separate and is not included in train/validation/robustness split.
- Official test files were not edited during audit/decontamination.

## 12) EDA figures

- Class distribution: `reports/figures/gtsrb_class_distribution.png`
- Size distribution (width): `reports/figures/gtsrb_width_distribution.png`
- Size distribution (height): `reports/figures/gtsrb_height_distribution.png`
- Aspect ratio distribution: `reports/figures/gtsrb_aspect_ratio_distribution.png`
- Split distribution: `reports/figures/gtsrb_split_distribution.png`
- 43-class sample grid: `reports/figures/gtsrb_sample_images.png`

## 13) Open issues

- None in current Phase 3 / 3.1 scope.

## 14) Readiness for Phase 4 (HOG + LinearSVC)

- READY: decontaminated split is available and train-official-test SHA overlap is 0 for internal development split.
