# DUPLICATE AUDIT REPORT - PHASE 3.1 (GTSRB)

Generated at (UTC): 2026-12-18T13:53:44.655465+00:00

## 1) Scope and constraints

- Audit SHA-256 duplicates between official train and official test.
- Do not modify raw images and do not modify official test.
- Keep legacy 58-class models unchanged.
- Decontamination is split-level exclusion only (manifest/CSV), no raw-file deletion.

## 2) Initial duplicate finding (before decontamination)

- Cross-source duplicate groups: **8**
- Cross-source duplicate pairs (train-test): **8**
- Cross-source duplicate images involved: **16**

## 3) Full list of duplicate SHA-256 groups

| # | SHA-256 | Train image | Test image | Train class | Test class | Train track | Test track | Train bytes | Test bytes | Byte-identical | Original split |
|---:|---|---|---|---:|---:|---:|---|---:|---:|---|---|
| 1 | `022b0ac5d1cd5bd8247efd1d86a8bf25b82e860d439a18785cce049603e0b351` | `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00013.ppm` | `data/raw/gtsrb/GTSRB_Final_Test_Images/03546.ppm` | 14 | 14 | 23 | NA | 7510 | 7510 | True | train |
| 2 | `09f1d99bd97749eb09b8610646a57546532803a13023fe794d279d1b946de1a2` | `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00006.ppm` | `data/raw/gtsrb/GTSRB_Final_Test_Images/04548.ppm` | 14 | 14 | 23 | NA | 5173 | 5173 | True | train |
| 3 | `274ec3e7103711ac6b230610c7a7cad0c204b523d82a8ba2b2bfcc00273f5240` | `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00016.ppm` | `data/raw/gtsrb/GTSRB_Final_Test_Images/09575.ppm` | 14 | 14 | 23 | NA | 8923 | 8923 | True | train |
| 4 | `2f0163a57e303d48e223165f028bf6606476d1b64d99e51702c49710ceba310c` | `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00003.ppm` | `data/raw/gtsrb/GTSRB_Final_Test_Images/11906.ppm` | 14 | 14 | 23 | NA | 4459 | 4459 | True | train |
| 5 | `9a7444ba2670f5609a6e9e248de348f29fee50b74181a6b173e23276ff432ade` | `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00000.ppm` | `data/raw/gtsrb/GTSRB_Final_Test_Images/02291.ppm` | 14 | 14 | 23 | NA | 3481 | 3481 | True | train |
| 6 | `ab504c720777af0cd39726a4cad39e0c55c44502972546399e949b8a0c9a9b19` | `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00010.ppm` | `data/raw/gtsrb/GTSRB_Final_Test_Images/03594.ppm` | 14 | 14 | 23 | NA | 5953 | 5953 | True | train |
| 7 | `c881a282286dd2e5113764df66b9b3fd532a959ca3b0bba415ab08b5146047d1` | `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00019.ppm` | `data/raw/gtsrb/GTSRB_Final_Test_Images/00666.ppm` | 14 | 14 | 23 | NA | 11359 | 11359 | True | train |
| 8 | `dee5810d840269237c8afbb246995ee5e391227af27565e3587b151815587ce6` | `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00007.ppm` | `data/raw/gtsrb/GTSRB_Final_Test_Images/09384.ppm` | 14 | 14 | 23 | NA | 5431 | 5431 | True | train |

## 4) Verification results

- Byte-level identity for all listed pairs: **True**
- Class ID match for all listed pairs: **True**
- Duplicate train images appearing in multiple internal splits: **0**
- Track metadata for official test: **NOT AVAILABLE** in provided official test inventory, so physical-track linkage train-test cannot be asserted beyond exact-byte duplicates.

## 5) Decontamination action applied

- Policy: exclude exact duplicate train images (SHA-256 overlap with official test) from internal development split CSV.
- Raw images were not changed/deleted.
- Official test images and GT were not changed.
- Isolated train image count: **8**

Isolated train paths:

- `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00000.ppm`
- `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00003.ppm`
- `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00006.ppm`
- `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00007.ppm`
- `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00010.ppm`
- `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00013.ppm`
- `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00016.ppm`
- `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00019.ppm`

## 6) Re-check after decontamination

- SHA-256 overlap (internal split vs official test): **0**
- Track leakage across train/validation/robustness: **0**
- Samples assigned to multiple splits: **0**
- Cross-split duplicate hashes (internal): **0**

Split counts before vs after:

| Split | Before | After | Removed |
|---|---:|---:|---:|
| robustness | 3840 | 3840 | 0 |
| train | 31229 | 31221 | 8 |
| validation | 4140 | 4140 | 0 |

Class counts changed by decontamination:

| Class ID | Before | After | Removed |
|---:|---:|---:|---:|
| 14 | 780 | 772 | 8 |

## 7) Files produced in this audit

- `data/manifests/gtsrb_train_test_duplicate_pairs.csv` (duplicate_pairs_csv)
- `data/processed/gtsrb43_track_split_seed42_decontaminated.csv` (decontaminated_split_csv)
- `data/manifests/gtsrb_split_class_counts_before_after_decontamination.csv` (class_delta_csv)
- `data/manifests/gtsrb_split_counts_before_after_decontamination.csv` (split_delta_csv)

## 8) Open points

- None in this audit scope.
