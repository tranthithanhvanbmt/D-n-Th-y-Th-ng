# PHASE 5.1 — RandomContrast và checkpoint audit

**Ngày audit:** 2026-12-19  
**Phạm vi:** chỉ đọc checkpoint/code/report/artifacts; nạp checkpoint và chạy suy luận trên split validation để xác minh. Không train, không cập nhật weights, không dùng robustness hoặc official test.

## 1. Kết luận nhanh

**PASS WITH CAVEAT.** Hai checkpoint best/last giống hệt nhau và tương ứng epoch 12. Validation Accuracy và F1-macro tính lại trực tiếp từ `deep_cnn_best.keras` trên đủ 4.140 ảnh validation khớp chính xác metrics JSON/metadata. Tuy nhiên, cả hai checkpoint thực tế lưu `RandomContrast.value_range=(0, 255)` trong khi preprocessing đưa ảnh về `[0, 1]`. Vì vậy `value_range` này không phù hợp với miền dữ liệu augmentation lúc train; một batch audit đã cho đầu ra augmentation tới `1.0663`. Caveat áp dụng cho phân phối đầu vào **khi training**; augmentation không thay đổi đầu vào khi validation/inference (`training=False`), và metric validation của checkpoint lưu được tái lập.

## 2. Kiểm tra trực tiếp checkpoint

| Thuộc tính | `deep_cnn_best.keras` | `deep_cnn_last.keras` |
|---|---:|---:|
| Kích thước | 11,001,582 bytes | 11,001,582 bytes |
| SHA-256 | `a982acf75ec2b52559cfd7816ca5b52ef0449012843d4e971307f32f8b1c1db8` | `a982acf75ec2b52559cfd7816ca5b52ef0449012843d4e971307f32f8b1c1db8` |
| Input shape | `(None, 64, 64, 3)` | `(None, 64, 64, 3)` |
| `RandomContrast.factor` trong config đã deserialize | `[0, 0.1]` | `[0, 0.1]` |
| `RandomContrast.value_range` đã deserialize | `[0, 255]` | `[0, 255]` |
| Optimizer iterations | 5,856 | 5,856 |
| Epoch suy ra | 12 | 12 |

Số bước mỗi epoch là `ceil(31,221 / 64) = 488`; `5,856 / 488 = 12`. Hai SHA-256 trùng nhau, nên best và last là cùng một artifact byte-for-byte, không chỉ cùng số epoch. Điều này cũng khớp metadata/report ghi epoch 12 là best và last.

## 3. Miền giá trị dữ liệu và RandomContrast

### Pipeline thực tế

Trong `src/gtsrb43/deep_cnn.py`, `_load_image_with_pillow()` thực hiện:

1. Pillow mở ảnh và chuyển sang RGB.
2. Resize bilinear thành `64×64`.
3. Chuyển thành `float32`.
4. Chia từng pixel cho `255.0`.

Do đó ảnh sau preprocessing có miền được chuẩn hóa theo `[0, 1]` (giá trị thực phụ thuộc nội dung ảnh). Đối chiếu batch validation đầu tiên gồm 64 ảnh: dtype `float32`, min `0.03137255`, max `1.0`. Trên ảnh đầu tiên `00003_00000.ppm`, pixel RGB gốc có min/max `[17, 244]`; sau resize, trước chia 255 là `[17, 243]`; sau chia 255 là `[0.06666667, 0.95294118]`.

### Cấu hình checkpoint so với source hiện tại

- Cả hai checkpoint thực tế lưu `value_range=[0,255]`, `factor=[0,0.1]`.
- Source hiện tại khai báo `value_range=(0.0, 1.0)`, nhưng checkpoints được resume từ model epoch 1 cũ và giữ cấu hình layer đã deserialize. Vì thế không thể dùng source hoặc trường metadata `contrast_factor=0.1` để suy ra cấu hình thực tế của checkpoint; phải đọc config trong checkpoint.
- Với input đã chia 255, `value_range=(0,255)` **không phù hợp**; miền khớp với preprocessing là `(0,1)`. Khi gọi augmentation trên batch mẫu với `training=True`, batch đầu vào `[0.03137, 1.0]` cho đầu ra `[0.02577, 1.06634]`, tức có pixel vượt 1. Đây là kiểm tra augmentation, không cập nhật model weights.
- `RandomContrast` nằm trong `train_augmentation`. `model.fit()` truyền chế độ training; quá trình validation của script dùng suy luận với `training=False`. Audit gọi trực tiếp augmentation ở chế độ `training=False` trên cùng batch và max absolute difference với input là `0.0`: augmentation là identity trong chế độ này. Report Phase 5 cũng ghi rõ checkpoint resume giữ range cũ, dù source mới đã được sửa sang `(0,1)`.

**Phạm vi ảnh hưởng:** mismatch thuộc augmentation của quá trình training và có thể làm thay đổi phân phối/biên độ đầu vào mà model học trên đó. Nó không được áp dụng trong validation/inference của artifacts đã lưu. Vì thế validation metrics tái lập được, nhưng kết quả phải được hiểu là của model được train/resume với cấu hình augmentation thực tế `(0,255)`, không phải cấu hình `(0,1)` trong source hiện tại.

## 4. Đối chiếu epoch, metric và artifacts

| Nguồn | Best/epoch 12 Val Accuracy | Val F1-macro | Nhận xét |
|---|---:|---:|---|
| Tính lại từ `deep_cnn_best.keras` trên validation (4,140 ảnh) | `0.9867149758454107` | `0.982004843762954` | Khớp metadata và validation metrics JSON chính xác |
| `deep_cnn_metadata.json` | `0.9867149758454107` | `0.982004843762954` | Khớp metrics JSON |
| `deep_cnn_validation_metrics.json` | `0.9867149758454107` | `0.982004843762954` | Khớp metadata |
| Training history, epoch 12 | `0.9867149591445923` | `0.982004843762954` | F1 khớp chính xác; Accuracy lệch khoảng `1.67×10⁻⁸` do cách tích lũy/precision của metric theo batch |
| `PHASE5_DEEP_CNN_REPORT.md` | `0.986715` (98.6715%) | `0.982005` (98.2005%) | Khớp sau khi làm tròn |

Các điểm nhất quán khác:

- Training history có 12 vị trí epoch; `validation_f1_epoch_end` kết thúc ở epoch 12, F1-macro `0.982004843762954`. Đây là F1 cao nhất trong lịch sử validation được lưu; report đánh dấu epoch 12 là best.
- `deep_cnn_metadata.json` và `deep_cnn_validation_metrics.json` có cùng các trường accuracy, precision-macro, recall-macro, F1-macro và F1-weighted, cùng giá trị đầy đủ.
- Validation metrics JSON lưu kết quả từ việc nạp best checkpoint; lần suy luận độc lập trong audit tái lập chính xác Accuracy và F1-macro trên toàn bộ validation split.
- Epoch log CSV có 11 dòng, epoch 2–12. Epoch 1 là checkpoint tiếp quản trước khi resume nên không có dòng training log đầy đủ; history giữ vị trí epoch 1 với loss/accuracy/thời gian là `NaN`, còn validation metric epoch 1 được ghi. Report cũng để dấu gạch ngang ở train loss/accuracy epoch 1 và mô tả resume từ epoch 1. Đây là thiếu dữ liệu training epoch 1 có ghi nhận, không phải mâu thuẫn về best epoch hay metric epoch 12.
- Metadata lưu `contrast_factor=0.1` nhưng không lưu `RandomContrast.value_range`; cấu hình range chỉ xác định được bằng cách deserialize checkpoint. Đây là thiếu trường metadata, không làm sai kết quả metric đã tái lập.

## 5. Tài liệu và artifacts đã đối chiếu

- `models/gtsrb43/deep_cnn/deep_cnn_best.keras`
- `models/gtsrb43/deep_cnn/deep_cnn_last.keras`
- `models/gtsrb43/deep_cnn/deep_cnn_metadata.json`
- `PHASE5_DEEP_CNN_REPORT.md`
- `src/gtsrb43/deep_cnn.py`
- `scripts/train_deep_cnn.py`
- `reports/phase5/deep_cnn_validation_metrics.json`
- `reports/phase5/deep_cnn_training_history.json`
- `reports/phase5/deep_cnn_epoch_log.csv`

**Kết luận cuối: PASS WITH CAVEAT** — artifacts và validation metrics nhất quán, nhưng checkpoint thực tế giữ `RandomContrast.value_range=(0,255)` trên dữ liệu đã chuẩn hóa `[0,1]`; caveat được xác định ở augmentation training và không xuất hiện trong validation/inference.
