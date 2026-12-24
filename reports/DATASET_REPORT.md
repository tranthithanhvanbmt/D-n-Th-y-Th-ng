# BÁO CÁO DỮ LIỆU — PHASE 3 + PHASE 3.1 (GTSRB)

**Thời điểm tạo báo cáo ban đầu (UTC):** `2026-12-18T13:53:44.655465+00:00`

## 1) Nguồn dữ liệu

- Trang benchmark chính thức: https://benchmark.ini.rub.de/gtsrb_dataset.html
- Trang kho lưu trữ chính thức: https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html
- Hồ sơ kiểm tra toàn vẹn tệp nén (SHA-256): `data/manifests/gtsrb_archives.json`

## 2) Điều kiện sử dụng áp dụng trong dự án

- Phạm vi sử dụng: nghiên cứu học thuật và thực nghiệm cục bộ cho dự án DT10 theo xác nhận của người dùng.
- Trích dẫn bắt buộc: Stallkamp et al. (IJCNN 2011).
- Quyền phân phối lại ảnh gốc **CHƯA được xác nhận**; toàn bộ ảnh gốc được loại trừ khỏi Git.
- Chi tiết rà soát nguồn dữ liệu: `reports/DATA_SOURCE_REVIEW.md`.

## 3) Tổng số lượng ảnh

- Tổng số ảnh huấn luyện chính thức (official training) phát hiện được: **39.209**
- Tổng số ảnh kiểm thử chính thức (official test) phát hiện được: **12.630**

## 4) Số lượng ảnh theo từng lớp (43 lớp, tập huấn luyện chính thức)

| Mã lớp (Class ID) | Số ảnh Train |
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

## 5) Kiểm tra ảnh hỏng / không đọc được

- Số ảnh train không đọc được: **0**
- Số ảnh test không đọc được: **0**

## 6) Kiểm tra ảnh trùng lặp (SHA-256)

- Tổng số nhóm trùng lặp (mọi ngữ cảnh): **8**
- Tổng số ảnh trùng lặp (mọi ngữ cảnh): **16**
- Số nhóm trùng lặp xuyên tập (train so với test): **8**
- Số ảnh trùng lặp xuyên tập (tổng hợp train + test): **16**
- Báo cáo kiểm tra và xác minh chi tiết: `reports/DUPLICATE_AUDIT_REPORT.md`.

## 7) Thống kê kích thước và tỷ lệ khung hình

- Khoảng chiều rộng tập train: `25 .. 243` px
- Khoảng chiều cao tập train: `25 .. 225` px
- Khoảng chiều rộng tập test: `25 .. 266` px
- Khoảng chiều cao tập test: `25 .. 232` px

## 8) Xác thực nhãn và tệp chú thích (annotation)

- Số tệp CSV chú thích bị thiếu trong các lớp train: **0**
- Số ảnh train bị thiếu so với tham chiếu trong CSV: **0**
- Số ảnh train không có nhãn: **0**
- Số sai lệch `class_id` trong tập train: **0**
- Số sai lệch kích thước ảnh trong tập train: **0**
- Số ảnh test bị thiếu so với tệp GT chính thức: **0**
- Số ảnh test không có nhãn: **0**
- Số sai lệch kích thước ảnh trong tập test: **0**

## 9) Kiểm tra mã track (Track ID) và chống rò rỉ dữ liệu

- Số lỗi phân tích `track_id` từ tên tệp train: **0**
- Tổng số nhóm track dùng để chia tập: **1.307**
- Số rò rỉ theo track xuyên qua các tập nội bộ (bản chia gốc): **0**
- Số mã băm SHA-256 trùng nhau xuyên tập nội bộ (bản chia gốc): **0**
- Tập Official Test không cung cấp metadata `track_id` đáng tin cậy để gom nhóm theo track vật lý.

## 10) Phân chia nội bộ phục vụ phát triển mô hình

- Tệp phân chia gốc: `data/processed/gtsrb43_track_split_seed42.csv`
  - Train: **31.229**
  - Validation: **4.140**
  - Robustness: **3.840**
- Tệp phân chia đã khử rò rỉ (Phase 3.1): `data/processed/gtsrb43_track_split_seed42_decontaminated.csv`
  - Train: **31.221**
  - Validation: **4.140**
  - Robustness: **3.840**
  - Số ảnh đã loại khỏi train do trùng mã băm với Official Test: **8**

## 11) Trạng thái tập Official Test

- Tập Official Test được giữ tách biệt hoàn toàn và không đưa vào tệp chia `train / validation / robustness`.
- Không chỉnh sửa bất kỳ tệp nào của Official Test trong quá trình kiểm tra và khử trùng lặp.

## 12) Biểu đồ phân tích khám phá dữ liệu (EDA)

- Phân bố lớp: `reports/figures/gtsrb_class_distribution.png`
- Phân bố chiều rộng: `reports/figures/gtsrb_width_distribution.png`
- Phân bố chiều cao: `reports/figures/gtsrb_height_distribution.png`
- Phân bố tỷ lệ khung hình: `reports/figures/gtsrb_aspect_ratio_distribution.png`
- Phân bố các tập chia (split): `reports/figures/gtsrb_split_distribution.png`
- Lưới ảnh mẫu 43 lớp (giữ cục bộ, không đẩy lên Git): `reports/figures/gtsrb_sample_images.png`

## 13) Vấn đề tồn đọng

- Không có vấn đề tồn đọng trong phạm vi Phase 3 / Phase 3.1.

## 14) Mức độ sẵn sàng cho Phase 4 (HOG + LinearSVC)

- **SẴN SÀNG:** Tệp phân chia đã khử rò rỉ sẵn sàng sử dụng và độ trùng lặp SHA-256 giữa tập phát triển nội bộ với Official Test bằng **0**.
