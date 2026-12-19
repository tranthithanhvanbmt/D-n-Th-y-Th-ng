# PHASE 5 — DEEP CNN REPORT (GTSRB43)

**Trạng thái:** HOÀN TẤT — **PASS** (12/12 epochs, không dùng official test, không dùng robustness để tuning, bảo toàn nguyên vẹn legacy58 và Phase 4 HOG + LinearSVC).

---

## 1. Trạng thái tiếp quản từ phiên trước

Khi tiếp quản Phase 5 vào ngày `2026-12-18`:
- **Tiến trình Python/TensorFlow cũ:** Không còn tiến trình nào đang chạy (đã kiểm tra cả trong và ngoài sandbox).
- **Checkpoint hiện có:** `models/gtsrb43/deep_cnn/deep_cnn_best.keras` (11,003,052 bytes, lưu lúc `2026-12-18@23:25:16`, Keras `3.16.0`).
  - SHA-256 bản tiếp quản: `d13c7399d3decdbdb2c4a1b0fb52a18b3ee6da568df68577602a71dc239dda35`.
  - Số bước tối ưu đã chạy: `optimizer.iterations = 488` → tương ứng đúng **1 epoch hoàn tất** (`ceil(31221 / 64) = 488`).
  - Learning rate: `0.001`.
  - Kết quả đánh giá validation của bản epoch 1 trước khi tiếp tục:
    - `val_loss`: `3.374152`
    - `val_accuracy`: `0.098551` (`9.86%`)
    - `val_f1_macro`: `0.065684` (`6.57%`)
    - `val_f1_weighted`: `0.068932` (`6.89%`)
- **Tài nguyên hệ thống tại thời điểm tiếp quản:** 16 logical CPU cores, TensorFlow `2.22.0` CPU-only (`GPUs: []`), RAM tổng `16.87 GB` (trống `~3.00 GB`, load `82%`), ổ D trống `34.13 GB`.
- **Các file kết quả còn thiếu lúc tiếp quản:** `deep_cnn_last.keras`, `deep_cnn_metadata.json`, `deep_cnn_model_summary.txt`, toàn bộ thư mục `reports/phase5/` (trống), và `PHASE5_DEEP_CNN_REPORT.md`.
- **Vấn đề kỹ thuật phát hiện và đã sửa ngay trước khi resume:**
  1. **Nghiêm trọng (data ordering + RAM):** Trong `build_tf_dataset()`, `dataset.shuffle(buffer_size=10000)` nằm **sau** `dataset.map(decode_and_preprocess)` trong khi manifest train được sắp xếp theo `class_id` (10,000 dòng đầu chỉ gồm lớp `0..8`, 10,000 dòng cuối chỉ gồm lớp `20..42`), vừa gây lệch thứ tự lớp nghiêm trọng trong mỗi epoch vừa chiếm `~491 MB` RAM cho shuffle buffer ảnh `float32`. Đã chuyển `shuffle(buffer_size=len(path_strings), seed=42, reshuffle_each_iteration=True)` lên **trước** `.map()` (chỉ shuffle chuỗi đường dẫn `< 2 MB` RAM và trộn đều cả 43 lớp).
  2. **Nhỏ (augmentation range):** `RandomContrast` trong `build_augmentation_layers()` chưa khai báo `value_range=(0.0, 1.0)` (mặc định Keras 3 là `[0, 255]`, khiến pixel `[0, 1]` có thể vượt nhẹ lên `~1.0379`). Đã sửa trong `src/gtsrb43/deep_cnn.py` cho mọi lần khởi tạo mới (xem lưu ý tương thích checkpoint resume ở mục 4 và 15).
  3. **Khả năng khôi phục & quan sát:** Đã bổ sung `--resume`, `--resume-checkpoint`, `--initial-epoch`, `--skip-training`, lưu lịch sử từng epoch tăng dần (`deep_cnn_epoch_log.csv`, `deep_cnn_training_history.json`, `deep_cnn_last.keras`), log tiến độ mỗi 100/488 steps, và tách đo latency preprocessing vs inference vs end-to-end trong `scripts/train_deep_cnn.py`.
- **Không train lại từ đầu:** Đã resume trực tiếp từ checkpoint epoch 1 (`deep_cnn_best.keras`, `initial_epoch=1`, `epochs=12`).

---

## 2. Những file đã có và file mới tạo / cập nhật

### File Phase 5 đã có từ phiên trước (được chỉnh sửa tối thiểu để sửa lỗi & hỗ trợ resume)
- `src/gtsrb43/deep_cnn.py`: sửa thứ tự shuffle trước decode; thêm `value_range=(0.0, 1.0)` cho `RandomContrast`; tách helper `preprocess_single_image()` khỏi `predict_single_image()`.
- `scripts/train_deep_cnn.py`: thêm resume từ checkpoint, `IncrementalHistoryCallback` (ghi JSON/CSV/last checkpoint mỗi epoch + log step), tách đo latency preprocessing vs inference vs end-to-end.
- `tests/test_deep_cnn_pipeline.py`: giữ nguyên 3 test cũ và bổ sung 3 test mới (`test_augmentation_contrast_bounded_unit_range`, `test_training_dataset_shuffles_across_all_classes`, `test_preprocess_single_image_matches_contract`).

### Artifact Phase 5 được sinh sau khi hoàn tất huấn luyện & đánh giá
- `models/gtsrb43/deep_cnn/deep_cnn_best.keras` (epoch 12, SHA-256: `a982acf75ec2b52559cfd7816ca5b52ef0449012843d4e971307f32f8b1c1db8`)
- `models/gtsrb43/deep_cnn/deep_cnn_last.keras` (trùng SHA-256 với best vì epoch 12 là epoch tốt nhất)
- `models/gtsrb43/deep_cnn/deep_cnn_metadata.json`
- `models/gtsrb43/deep_cnn/deep_cnn_model_summary.txt`
- `reports/phase5/deep_cnn_epoch_log.csv`
- `reports/phase5/deep_cnn_training_history.json`
- `reports/phase5/deep_cnn_validation_metrics.json`
- `reports/phase5/deep_cnn_validation_classification_report.csv`
- `reports/phase5/deep_cnn_confusion_matrix_validation.png`
- `reports/phase5/deep_cnn_training_curves.png`
- `reports/phase5/phase4_phase5_comparison.csv`
- `PHASE5_DEEP_CNN_REPORT.md` (báo cáo này)

---

## 3. Kiến trúc Deep CNN

- **Tên mô hình:** `gtsrb43_deep_cnn`
- **Đầu vào:** `(None, 64, 64, 3)` (RGB float32 trong `[0, 1]`)
- **Augmentation nội tại (chỉ kích hoạt khi `training=True`):** `train_augmentation`
- **4 Convolution blocks** (`Conv2D 3×3 same use_bias=False → BatchNorm → ReLU` × 2 → `MaxPooling2D(2)` → `Dropout(0.25)`):
  - Block 1: `32` filters (`64×64 → 32×32`)
  - Block 2: `64` filters (`32×32 → 16×16`)
  - Block 3: `128` filters (`16×16 → 8×8`)
  - Block 4: `192` filters (`8×8 → 4×4`)
- **Classification head:** `GlobalAveragePooling2D (192)` → `Dense(256, use_bias=False)` → `BatchNorm` → `ReLU` → `Dropout(0.5)` → `Dense(43, activation="softmax")`
- **Số tham số** (theo `deep_cnn_model_summary.txt`):
  - Trainable params: `901,899` (`3.44 MB`)
  - Non-trainable params: `2,176` (`8.50 KB`)
  - Optimizer params: `1,803,800` (`6.88 MB`)
  - Tổng params (bao gồm optimizer): `2,707,875` (`10.33 MB`)
  - Output shape: `(None, 43)` (43 lớp GTSRB, ID `0–42`).

---

## 4. Preprocessing và Augmentation

### Dataset & manifest bắt buộc
- Manifest: `data/processed/gtsrb43_track_split_seed42_decontaminated.csv`
- SHA-256 manifest: `d67b5745eeeab5fbd807faf59bafd033f2a456285295110da68bfd133778d761`
- Split counts đã xác thực khớp 100%:
  - `train`: `31,221`
  - `validation`: `4,140`
  - `robustness`: `3,840` (không dùng tuning)
  - `official test`: `12,630` (không sử dụng trong Phase 5)
- Không trộn `legacy58`. Không có overlap giữa `train` và `validation`.

### Preprocessing (PIL loader cho định dạng `.ppm`)
- Mở ảnh bằng Pillow (`Image.open`), chuyển sang `RGB`.
- Resize bilinear về `64×64`.
- Chuyển `float32`, chuẩn hóa chia `255.0` về `[0, 1]`.
- Validation: giữ nguyên ảnh gốc, **không augmentation**.

### Augmentation (chỉ áp dụng cho `train`)
- `RandomRotation(factor=0.06, fill_mode="reflect", seed=42)`
- `RandomTranslation(height_factor=0.08, width_factor=0.08, fill_mode="reflect", seed=42)`
- `RandomZoom(height_factor=(-0.10, 0.0), width_factor=(-0.10, 0.0), fill_mode="reflect", seed=42)`
- `RandomContrast(factor=0.10, seed=42)` — **không dùng horizontal flip**.
  - *Ghi chú tương thích checkpoint:* Do lần chạy này resume từ checkpoint epoch 1 đã lưu ở phiên trước, layer `random_contrast` được deserialize giữ `value_range=(0, 255)` (đã đo trên ảnh test: sai khác trung bình `0.0096`, biên đầu ra `[0.0000, 1.0379]`). Mã nguồn `src/gtsrb43/deep_cnn.py` đã được sửa sang `value_range=(0.0, 1.0)` cho các lần train mới từ đầu.

---

## 5. Hyperparameters

- **Seed:** `42` (`tf.keras.utils.set_random_seed(42)` + `tf.config.experimental.enable_op_determinism()`)
- **Optimizer:** `Adam` (`learning_rate=0.001`)
- **Loss:** `SparseCategoricalCrossentropy`
- **Class weighting:** `balanced` (tính riêng từ split `train`)
- **Batch size:** `64` (`488` steps/epoch)
- **Epochs:** `12` (resume từ `initial_epoch=1` sau epoch 1 có sẵn)
- **Callbacks:**
  - `ValidationMacroF1Callback` (tính `val_f1_macro`, `val_f1_weighted` cuối mỗi epoch)
  - `ModelCheckpoint` (theo `val_f1_macro`, `mode="max"`, `save_best_only=True`, `initial_value_threshold=0.065684`)
  - `EarlyStopping` (theo `val_f1_macro`, `patience=6`, `restore_best_weights=True`)
  - `ReduceLROnPlateau` (theo `val_f1_macro`, `factor=0.5`, `patience=3`, `min_lr=1e-6`)
  - `IncrementalHistoryCallback` (lưu `deep_cnn_training_history.json`, `deep_cnn_epoch_log.csv`, `deep_cnn_last.keras` mỗi epoch)
- **Môi trường:** Python `3.12.10`, TensorFlow `2.22.0`, NumPy `2.5.5`, Pandas `3.1.2`, scikit-learn `1.10.0`, Pillow `13.0.0`, Matplotlib `3.11.2`, Windows 11 CPU-only (`Intel64 Family 6 Model 154 Stepping 3`).

---

## 6. Lịch sử các epoch đã chạy

Tổng thời gian chạy resume (epochs 2–12): **`2721.31` giây (~45.4 phút)**; tổng optimizer iterations cuối: **`5856` (`12 × 488`)**.

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Val F1-macro | Val F1-weighted | LR | Thời gian (s) | Ghi chú |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | — | — | 3.374152 | 0.098551 | 0.065684 | 0.068932 | 0.001 | — | Checkpoint tiếp quản từ phiên trước (trước khi sửa shuffle) |
| 2 | 1.884074 | 0.355562 | 1.988068 | 0.348792 | 0.308662 | 0.329525 | 0.001 | 290.82 | New best |
| 3 | 0.751606 | 0.709587 | 0.686992 | 0.774396 | 0.757104 | 0.750568 | 0.001 | 311.72 | New best |
| 4 | 0.277378 | 0.892540 | 0.210513 | 0.938406 | 0.934737 | 0.938409 | 0.001 | 313.57 | New best (vượt HOG+SVM) |
| 5 | 0.173419 | 0.935172 | 0.173449 | 0.949517 | 0.935171 | 0.948283 | 0.001 | 242.07 | New best |
| 6 | 0.108286 | 0.960411 | 0.165006 | 0.956763 | 0.943382 | 0.955768 | 0.001 | 236.62 | New best |
| 7 | 0.103095 | 0.963198 | 0.193966 | 0.944203 | 0.946474 | 0.944454 | 0.001 | 233.43 | New best |
| 8 | 0.069687 | 0.974024 | 0.133500 | 0.969082 | 0.957477 | 0.968587 | 0.001 | 242.68 | New best |
| 9 | 0.052594 | 0.979853 | 0.081017 | 0.975604 | 0.967004 | 0.975472 | 0.001 | 230.46 | New best |
| 10 | 0.054558 | 0.979885 | 0.129456 | 0.966908 | 0.955928 | 0.967420 | 0.001 | 229.86 | Không cải thiện |
| 11 | 0.044548 | 0.983120 | 0.094140 | 0.970290 | 0.970694 | 0.970421 | 0.001 | 194.84 | New best |
| **12** | **0.055753** | **0.979949** | **0.036975** | **0.986715** | **0.982005** | **0.986542** | **0.001** | **193.63** | **Best checkpoint (selected)** |

---

## 7. Kết quả training và validation (best model — Epoch 12)

- **Train (epoch 12):** Loss = `0.055753`, Accuracy = `0.979949` (`97.99%`)
- **Validation (4,140 ảnh):**
  - **Loss:** `0.036975`
  - **Accuracy:** `0.986715` (`98.6715%`, `4,085 / 4,140` đúng, chỉ `55` lỗi)
  - **Precision macro:** `0.985863` (`98.5863%`)
  - **Recall macro:** `0.980094` (`98.0094%`)
  - **F1-macro:** `0.982005` (`98.2005%`)
  - **F1-weighted:** `0.986542` (`98.6542%`)
- **Số lớp đạt F1 = 1.0000:** **18 / 43 lớp** (`[10, 14, 15, 17, 19, 20, 21, 22, 23, 26, 27, 32, 33, 35, 36, 39, 41, 42]`).

---

## 8. Training curves

- Biểu đồ Loss, Accuracy, Validation F1 (epochs 1–12): `reports/phase5/deep_cnn_training_curves.png`
- Dữ liệu gốc: `reports/phase5/deep_cnn_training_history.json`, `reports/phase5/deep_cnn_epoch_log.csv`.
- Nhận xét: Sau khi sửa lỗi shuffle, đường loss giảm đều từ `3.3742` (epoch 1) xuống `0.0370` (epoch 12), không xuất hiện overfitting rõ rệt (ở epoch 12 `val_acc=98.67%` thậm chí nhỉnh hơn `train_acc=97.99%` do training chịu augmentation & dropout).

---

## 9. Confusion matrix

- Kích thước: `43 × 43`, tổng phần tử `4,140` (`4,085` đúng trên đường chéo, `55` nhầm ngoài đường chéo).
- Biểu đồ: `reports/phase5/deep_cnn_confusion_matrix_validation.png`.
- **Top 10 cặp nhầm lẫn phổ biến nhất (true → pred):**

| Số mẫu nhầm | True class | Pred class |
|---:|---:|---:|
| 9 | 29 | 3 |
| 7 | 34 | 40 |
| 7 | 7 | 8 |
| 4 | 8 | 7 |
| 4 | 2 | 5 |
| 3 | 0 | 4 |
| 2 | 31 | 18 |
| 2 | 8 | 5 |
| 2 | 2 | 8 |
| 1 | 34 | 38 |

---

## 10. Per-class analysis

### Top 5 lớp tốt nhất (theo F1, ưu tiên support cao)
| class_id | precision | recall | f1_score | support |
|---:|---:|---:|---:|---:|
| 10 | 1.0000 | 1.0000 | 1.0000 | 210 |
| 17 | 1.0000 | 1.0000 | 1.0000 | 120 |
| 35 | 1.0000 | 1.0000 | 1.0000 | 120 |
| 14 | 1.0000 | 1.0000 | 1.0000 | 90 |
| 15 | 1.0000 | 1.0000 | 1.0000 | 60 |

### Top 5 lớp yếu nhất (theo F1)
| class_id | precision | recall | f1_score | support | So với HOG+SVM (F1) |
|---:|---:|---:|---:|---:|---:|
| 29 | 0.9545 | 0.7000 | 0.8077 | 30 | 0.8302 (`-0.0225`) |
| 40 | 0.8108 | 1.0000 | 0.8955 | 30 | 0.0000 (`+0.8955`) |
| 0 | 0.9630 | 0.8667 | 0.9123 | 30 | 0.7755 (`+0.1368`) |
| 34 | 1.0000 | 0.8500 | 0.9189 | 60 | 0.8039 (`+0.1150`) |
| 8 | 0.9351 | 0.9600 | 0.9474 | 150 | 0.8881 (`+0.0593`) |

Điểm nổi bật: **Class 40** từng sụp đổ hoàn toàn ở HOG + LinearSVC (`F1 = 0.0000`), nay đạt **`F1 = 0.8955` (Recall = `1.0000`)**. Lớp yếu nhất còn lại là **Class 29** (support nhỏ chỉ 30 ảnh, nhầm 9 ảnh sang Class 3) và cặp tốc độ **7 ↔ 8** (11 lỗi tổng cộng).

---

## 11. So sánh với HOG + LinearSVC (Phase 4)

| Chỉ số | HOG + LinearSVC (Phase 4) | Deep CNN (Phase 5) | Chênh lệch (Phase 5 − Phase 4) |
|---|---:|---:|---:|
| Accuracy | `0.920290` (`92.03%`) | **`0.986715` (`98.67%`)** | **`+0.066425` (`+6.64%`)** |
| Precision macro | `0.914813` (`91.48%`) | **`0.985863` (`98.59%`)** | **`+0.071050` (`+7.11%`)** |
| Recall macro | `0.907472` (`90.75%`) | **`0.980094` (`98.01%`)** | **`+0.072622` (`+7.26%`)** |
| F1-macro | `0.908060` (`90.81%`) | **`0.982005` (`98.20%`)** | **`+0.073945` (`+7.39%`)** |
| F1-weighted | `0.917623` (`91.76%`) | **`0.986542` (`98.65%`)** | **`+0.068919` (`+6.89%`)** |
| Validation time (s) | `0.046675` *(chỉ SVM predict trên HOG đã trích sẵn)* | `8.009680` *(end-to-end PIL + CNN batch=64)* | `+7.963005` |

*Lưu ý công bằng khi so sánh latency:* Số `0.046675s` của Phase 4 chỉ đo `LinearSVC.predict()` trên ma trận HOG đã trích xuất sẵn trong RAM, chưa gồm thời gian đọc ảnh + trích đặc trưng HOG (`skimage.feature.hog`). Số của Phase 5 tách rõ từng phần bên dưới.

---

## 12. Inference latency (phân tách preprocessing vs inference vs end-to-end)

Đo trên CPU Windows (TensorFlow `2.22.0`, `batch_size=64` cho toàn tập validation và `batch_size=1` sau khi warmup cho single-image, `n=150`):

### 12.1. Toàn tập validation (`n = 4,140`, streaming batch 64)
| Giai đoạn | Tổng thời gian (s) | Trung bình/ảnh (s) | Throughput (ảnh/giây) |
|---|---:|---:|---:|
| Preprocessing (PIL open + RGB + resize 64×64 + /255) | `1.373831` | `0.00033184` | — |
| Inference (CNN forward pass) | `6.635849` | `0.00160286` | `623.88` |
| **End-to-end (Preprocessing + Inference)** | **`8.009680`** | **`0.00193471`** | **`516.87`** |

### 12.2. Single-image latency (`n = 150`, batch = 1, eager call, warm)
| Giai đoạn | Mean (s) | Median (s) | p95 (s) |
|---|---:|---:|---:|
| Preprocessing | `0.00072696` | `0.00067470` | `0.00101796` |
| Inference (`model(batch, training=False)`) | `0.85494778` | `0.77064010` | `1.37335558` |
| **End-to-end** | **`0.85567474`** | **`0.77128735`** | **`1.37426489`** |

*Nhận xét:* Chi phí gọi eager `model(x, training=False)` với `batch=1` trên CPU TensorFlow 2.22 khá cao (`~0.77s` median do overhead dispatch từng op); trong khi suy luận theo batch 64 chỉ mất `~1.60 ms/ảnh`. Ở Phase 7 (Streamlit), nên bọc hàm suy luận đơn ảnh bằng `@tf.function` hoặc TFLite/ONNX nếu cần giảm độ trễ tương tác thời gian thực.

---

## 13. Checkpoint và đường dẫn model

- **Best model:** `models/gtsrb43/deep_cnn/deep_cnn_best.keras` (`SHA-256: a982acf75ec2b52559cfd7816ca5b52ef0449012843d4e971307f32f8b1c1db8`)
- **Last model:** `models/gtsrb43/deep_cnn/deep_cnn_last.keras` (`SHA-256: a982acf75ec2b52559cfd7816ca5b52ef0449012843d4e971307f32f8b1c1db8`)
- **Metadata:** `models/gtsrb43/deep_cnn/deep_cnn_metadata.json`
- **Model summary:** `models/gtsrb43/deep_cnn/deep_cnn_model_summary.txt`
- **Validation metrics JSON:** `reports/phase5/deep_cnn_validation_metrics.json`
- **Classification report CSV:** `reports/phase5/deep_cnn_validation_classification_report.csv`
- **Epoch log CSV:** `reports/phase5/deep_cnn_epoch_log.csv`
- **Training history JSON:** `reports/phase5/deep_cnn_training_history.json`
- **Training curves PNG:** `reports/phase5/deep_cnn_training_curves.png`
- **Confusion matrix PNG:** `reports/phase5/deep_cnn_confusion_matrix_validation.png`
- **Comparison CSV:** `reports/phase5/phase4_phase5_comparison.csv`

---

## 14. Kết quả kiểm thử

- **PASS:** `python -m py_compile src/gtsrb43/deep_cnn.py scripts/train_deep_cnn.py tests/test_deep_cnn_pipeline.py` (exit 0).
- **PASS:** Unit tests Phase 3 + Phase 4 + Phase 5 (`12 tests in 0.628s`, `OK`):
  - `tests.test_prepare_gtsrb` (4 tests) — OK
  - `tests.test_hog_svm_pipeline` (2 tests) — OK
  - `tests.test_deep_cnn_pipeline` (6 tests) — OK
- **PASS:** Tải lại cả `deep_cnn_best.keras` và `deep_cnn_last.keras`; kiểm tra `input_shape=(None, 64, 64, 3)`, `output_shape=(None, 43)`, `optimizer.iterations=5856`.
- **PASS:** Confusion matrix có kích thước `(43, 43)`, tổng `4,140`, đúng `4,085`, sai `55`.
- **PASS:** Dự đoán ảnh mẫu validation (nhãn trong `0–42`, tổng softmax `1.000000`):
  - `00000/00003_00000.ppm`: true=`0`, pred=`4`, prob=`0.4886`, sum=`1.000000`
  - `00010/00000_00000.ppm`: true=`10`, pred=`10`, prob=`1.0000`, sum=`1.000000`
  - `00020/00000_00000.ppm`: true=`20`, pred=`20`, prob=`0.9682`, sum=`1.000000`
  - `00030/00001_00000.ppm`: true=`30`, pred=`30`, prob=`1.0000`, sum=`1.000000`
  - `00040/00003_00000.ppm`: true=`40`, pred=`40`, prob=`1.0000`, sum=`1.000000`
- **PASS:** Kiểm tra bảo toàn SHA-256 trước và sau Phase 5 (không thay đổi dù 1 byte):
  - `app.py`: `804F4E1D9A1BADAF10E08DA8357C58864EBCA182AF73D1EBE6E84E4B5EB75E0E` — KHÔNG ĐỔI
  - `traffic_sign_model.keras`: `629055FE10757AA97B689F139433C1ABA77C3146D7287243FDB2BF7AB5089E28` — KHÔNG ĐỔI
  - `best_traffic_sign_model.keras` (output `(None, 58)`): `4CC69FEBA4B96B10776CB29062079EAA03CA09C908C5FF0A83DD090DB8DED2C8` — KHÔNG ĐỔI
  - `models/gtsrb43/hog_svm/hog_svm_bundle.joblib`: `95FA1AA682E011AF9C44A57C17BE5A20BFC6CBEB41C600A899AE449CDB3EC22A` — KHÔNG ĐỔI
  - `models/gtsrb43/hog_svm/hog_svm_metadata.json`: `4C3E5EA0DCCF2B1955615FDBCE298F23EEE6753F4CD1D130D48BC7F265DC1137` — KHÔNG ĐỔI
  - `data/processed/gtsrb43_track_split_seed42_decontaminated.csv`: `D67B5745EEEAB5FBD807FAF59BAFD033F2A456285295110DA68BFD133778D761` — KHÔNG ĐỔI

---

## 15. Hạn chế còn tồn tại

1. **Huấn luyện CPU-only Windows:** Mỗi epoch tốn `~194–314` giây (tổng 11 epoch resume mất `45.4` phút); chưa có GPU CUDA/WSL2.
2. **Độ trễ eager single-image cao (`~0.77s` median):** Cần biên dịch đồ thị (`@tf.function`) hoặc tối ưu runtime khi tích hợp vào giao diện Streamlit ở Phase 7.
3. **Resumed `RandomContrast` config:** Vì tiếp tục từ checkpoint epoch 1 có sẵn, layer `random_contrast` trong artifact hiện tại giữ `value_range=(0, 255)` (đã sửa thành `(0.0, 1.0)` trong mã nguồn cho lần train mới). Dù vậy mô hình vẫn hội tụ rất tốt (`98.67%` Acc / `98.20%` F1-macro).
4. **Dừng ở epoch 12 (`val_f1_macro` vẫn đang tăng ở epoch 12):** Với ngân sách CPU thực tế, chưa chạy tiếp đến epoch 15–25 (hoặc kích hoạt `ReduceLROnPlateau`). Nếu muốn tối ưu thêm trước Phase 10, có thể resume từ `deep_cnn_last.keras` trên GPU/Colab.
5. **Chưa đánh giá trên `robustness` hoặc `official test`:** Theo đúng policy Phase 5, các con số trên chỉ thuộc split `validation` (`4,140` ảnh).
6. **So sánh latency chưa hoàn toàn đồng nhất đơn vị với Phase 4:** Số `0.0467s` của Phase 4 chưa tính thời gian trích đặc trưng HOG từ đĩa; cần đo lại end-to-end cùng điều kiện batch=1 cho cả 3 mô hình ở Phase 10.
7. **Lớp yếu còn lại:** Class 29 (`F1=0.8077`, support `30`) và Class 40 (`F1=0.8955`, support `30`) có số lượng mẫu validation nhỏ nên nhạy cảm với vài lỗi phân loại.

---

## Appendix — Validation classification report (43 lớp)

```text
              precision    recall  f1-score   support

           0     0.9630    0.8667    0.9123        30
           1     0.9959    1.0000    0.9979       240
           2     1.0000    0.9667    0.9831       240
           3     0.9371    0.9933    0.9644       150
           4     0.9858    0.9905    0.9881       210
           5     0.9626    1.0000    0.9809       180
           6     0.9836    1.0000    0.9917        60
           7     0.9728    0.9533    0.9630       150
           8     0.9351    0.9600    0.9474       150
           9     0.9934    1.0000    0.9967       150
          10     1.0000    1.0000    1.0000       210
          11     1.0000    0.9933    0.9967       150
          12     1.0000    0.9952    0.9976       210
          13     0.9953    1.0000    0.9976       210
          14     1.0000    1.0000    1.0000        90
          15     1.0000    1.0000    1.0000        60
          16     1.0000    0.9833    0.9916        60
          17     1.0000    1.0000    1.0000       120
          18     0.9835    0.9917    0.9876       120
          19     1.0000    1.0000    1.0000        30
          20     1.0000    1.0000    1.0000        30
          21     1.0000    1.0000    1.0000        30
          22     1.0000    1.0000    1.0000        30
          23     1.0000    1.0000    1.0000        60
          24     1.0000    0.9333    0.9655        30
          25     0.9934    1.0000    0.9967       150
          26     1.0000    1.0000    1.0000        60
          27     1.0000    1.0000    1.0000        30
          28     0.9836    1.0000    0.9917        60
          29     0.9545    0.7000    0.8077        30
          30     0.9836    1.0000    0.9917        60
          31     1.0000    0.9667    0.9831        90
          32     1.0000    1.0000    1.0000        30
          33     1.0000    1.0000    1.0000        60
          34     1.0000    0.8500    0.9189        60
          35     1.0000    1.0000    1.0000       120
          36     1.0000    1.0000    1.0000        30
          37     0.9677    1.0000    0.9836        30
          38     0.9906    1.0000    0.9953       210
          39     1.0000    1.0000    1.0000        30
          40     0.8108    1.0000    0.8955        30
          41     1.0000    1.0000    1.0000        30
          42     1.0000    1.0000    1.0000        30

    accuracy                         0.9867      4140
   macro avg     0.9859    0.9801    0.9820      4140
weighted avg     0.9872    0.9867    0.9865      4140
```
