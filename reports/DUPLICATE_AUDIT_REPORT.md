# BÁO CÁO KIỂM TRA TRÙNG LẶP ẢNH (SHA-256) — PHASE 3.1 (GTSRB)

**Thời điểm tạo báo cáo ban đầu (UTC):** `2026-12-18T13:53:44.655465+00:00`

## 1) Phạm vi và ràng buộc

- Kiểm tra trùng lặp mã băm SHA-256 giữa tập huấn luyện chính thức (`official train`) và tập kiểm thử chính thức (`official test`).
- Không chỉnh sửa hoặc xóa ảnh gốc và không chỉnh sửa tập `official test`.
- Giữ nguyên vẹn toàn bộ các mô hình Legacy 58 lớp.
- Quá trình khử trùng lặp (decontamination) chỉ thực hiện loại trừ ở mức tệp phân chia (manifest/CSV), không xóa tệp ảnh gốc trên đĩa.

## 2) Phát hiện trùng lặp ban đầu (trước khi khử rò rỉ)

- Số nhóm trùng lặp xuyên tập: **8**
- Số cặp trùng lặp xuyên tập (`train` – `test`): **8**
- Tổng số ảnh liên quan: **16**

## 3) Danh sách đầy đủ các nhóm trùng SHA-256

| # | SHA-256 | Ảnh tập Train | Ảnh tập Test | Lớp Train | Lớp Test | Track Train | Track Test | Kích thước Train (B) | Kích thước Test (B) | Giống nhau từng byte | Tập chia gốc |
|---:|---|---|---|---:|---:|---:|---|---:|---:|---|---|
| 1 | `022b0ac5d1cd5bd8247efd1d86a8bf25b82e860d439a18785cce049603e0b351` | `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00013.ppm` | `data/raw/gtsrb/GTSRB_Final_Test_Images/03546.ppm` | 14 | 14 | 23 | NA | 7510 | 7510 | True | train |
| 2 | `09f1d99bd97749eb09b8610646a57546532803a13023fe794d279d1b946de1a2` | `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00006.ppm` | `data/raw/gtsrb/GTSRB_Final_Test_Images/04548.ppm` | 14 | 14 | 23 | NA | 5173 | 5173 | True | train |
| 3 | `274ec3e7103711ac6b230610c7a7cad0c204b523d82a8ba2b2bfcc00273f5240` | `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00016.ppm` | `data/raw/gtsrb/GTSRB_Final_Test_Images/09575.ppm` | 14 | 14 | 23 | NA | 8923 | 8923 | True | train |
| 4 | `2f0163a57e303d48e223165f028bf6606476d1b64d99e51702c49710ceba310c` | `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00003.ppm` | `data/raw/gtsrb/GTSRB_Final_Test_Images/11906.ppm` | 14 | 14 | 23 | NA | 4459 | 4459 | True | train |
| 5 | `9a7444ba2670f5609a6e9e248de348f29fee50b74181a6b173e23276ff432ade` | `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00000.ppm` | `data/raw/gtsrb/GTSRB_Final_Test_Images/02291.ppm` | 14 | 14 | 23 | NA | 3481 | 3481 | True | train |
| 6 | `ab504c720777af0cd39726a4cad39e0c55c44502972546399e949b8a0c9a9b19` | `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00010.ppm` | `data/raw/gtsrb/GTSRB_Final_Test_Images/03594.ppm` | 14 | 14 | 23 | NA | 5953 | 5953 | True | train |
| 7 | `c881a282286dd2e5113764df66b9b3fd532a959ca3b0bba415ab08b5146047d1` | `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00019.ppm` | `data/raw/gtsrb/GTSRB_Final_Test_Images/00666.ppm` | 14 | 14 | 23 | NA | 11359 | 11359 | True | train |
| 8 | `dee5810d840269237c8afbb246995ee5e391227af27565e3587b151815587ce6` | `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00007.ppm` | `data/raw/gtsrb/GTSRB_Final_Test_Images/09384.ppm` | 14 | 14 | 23 | NA | 5431 | 5431 | True | train |

## 4) Kết quả xác minh

- Trùng khớp từng byte cho toàn bộ các cặp được liệt kê: **Đúng (True)**
- Trùng khớp `Class ID` cho toàn bộ các cặp được liệt kê: **Đúng (True)**
- Số ảnh trùng lặp xuất hiện ở nhiều tập chia nội bộ khác nhau: **0**
- Metadata `track_id` của tập `official test`: **KHÔNG CÓ SẴN** trong hồ sơ tập kiểm thử chính thức được cung cấp, do đó không thể khẳng định liên kết track vật lý giữa train và test ngoài các ảnh trùng khớp từng byte.

## 5) Hành động khử rò rỉ (Decontamination) đã áp dụng

- Nguyên tắc: loại bỏ các ảnh train trùng chính xác (trùng mã băm SHA-256 với `official test`) khỏi tệp CSV phân chia phát triển nội bộ.
- Không sửa đổi hay xóa bất kỳ ảnh gốc nào.
- Không sửa đổi ảnh hay nhãn GT của `official test`.
- Số lượng ảnh train đã cô lập: **8**

Danh sách đường dẫn ảnh train đã cô lập:

- `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00000.ppm`
- `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00003.ppm`
- `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00006.ppm`
- `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00007.ppm`
- `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00010.ppm`
- `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00013.ppm`
- `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00016.ppm`
- `data/raw/gtsrb/GTSRB_Final_Training_Images/00014/00023_00019.ppm`

## 6) Kiểm tra lại sau khi khử rò rỉ

- Trùng SHA-256 giữa tập chia nội bộ và `official test`: **0**
- Rò rỉ theo track xuyên qua `train / validation / robustness`: **0**
- Số mẫu bị gán vào nhiều hơn một tập chia: **0**
- Trùng mã băm xuyên tập nội bộ: **0**

Số lượng mẫu theo từng tập trước và sau khi khử rò rỉ:

| Tập chia (Split) | Trước | Sau | Đã loại |
|---|---:|---:|---:|
| robustness | 3840 | 3840 | 0 |
| train | 31229 | 31221 | 8 |
| validation | 4140 | 4140 | 0 |

Lớp có số lượng thay đổi sau khi khử rò rỉ:

| Mã lớp (Class ID) | Trước | Sau | Đã loại |
|---:|---:|---:|---:|
| 14 | 780 | 772 | 8 |

## 7) Các tệp sinh ra từ đợt kiểm tra này

- `data/manifests/gtsrb_train_test_duplicate_pairs.csv` *(danh sách cặp trùng train–test)*
- `data/processed/gtsrb43_track_split_seed42_decontaminated.csv` *(tệp chia tập đã khử rò rỉ)*
- `data/manifests/gtsrb_split_class_counts_before_after_decontamination.csv` *(biến động số lượng theo lớp)*
- `data/manifests/gtsrb_split_counts_before_after_decontamination.csv` *(biến động số lượng theo tập)*

## 8) Vấn đề tồn đọng

- Không có vấn đề tồn đọng trong phạm vi kiểm tra này.
