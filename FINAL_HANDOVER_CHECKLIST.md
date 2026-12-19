# FINAL HANDOVER CHECKLIST — DỰ ÁN DT10

**Dự án:** DT10 — Hệ thống Nhận diện Biển báo Giao thông & Cảnh báo Luật  
**Thư mục bàn giao:** `d:\xamp\KTHP_Thang\traffic-sign-recognition-app`  
**Ngày bàn giao:** `2026-12-19`  
**Trạng thái Phase 10:** **PASS** (6/6 tiêu chí Mục 9)  
**Trạng thái tổng thể dự án:** **PASS WITH CAVEAT** *(xem Mục 4 — Công bố Caveat bắt buộc)*

---

## 1. Checklist hoàn thành theo từng giai đoạn (Phase 3 – Phase 10)

- [x] **Phase 3 — Kiểm kê & Chuẩn bị GTSRB43:** Kiểm kê `39,209` ảnh train và `12,630` ảnh Official Test; khóa Official Test cho tới Phase 10 (`DATASET_REPORT.md`).
- [x] **Phase 3.1 — Audit trùng lặp SHA-256 & Khử rò rỉ:** Loại 8 ảnh trùng hash gây rò rỉ; tạo manifest chuẩn `data/processed/gtsrb43_track_split_seed42_decontaminated.csv` (`train=31,221`, `validation=4,140`, `robustness=3,840`, `0` rò rỉ track/hash) (`DUPLICATE_AUDIT_REPORT.md`).
- [x] **Phase 4 — HOG + LinearSVC (`C=0.1`):** Baseline cổ điển 43 lớp; Validation `92.03%` Acc / `90.81%` F1-m; không hiển thị confidence giả (`PHASE4_HOG_SVM_REPORT.md`).
- [x] **Phase 5 & 5.1 — Deep CNN 43 lớp & Audit độc lập:** Validation `98.67%` Acc / `98.20%` F1-m; ghi nhận minh bạch caveat `RandomContrast.value_range=(0,255)` lúc train (`PHASE5_DEEP_CNN_REPORT.md`, `PHASE5_1_AUDIT_REPORT.md`).
- [x] **Phase 6 — MobileNetV2 Transfer Learning (Thử nghiệm):** Validation `53.91%` Acc / `44.89%` F1-m; gắn nhãn nghiêm ngặt là mô hình thử nghiệm (`PHASE6_MOBILENETV2_REPORT.md`).
- [x] **Phase 7 — Tích hợp Streamlit đa trang:** Cô lập hoàn toàn `pages/1_GTSRB43_DT10.py` với Legacy58 (`app.py`), Deep CNN mặc định, mô phỏng Blur/Low Light/Noise không ghi đè ảnh gốc, smoke test trình duyệt đạt (`PHASE7_STREAMLIT_REPORT.md`).
- [x] **Phase 8 — Đánh giá độ bền (Robustness):** Đánh giá 3 mô hình × 13 điều kiện trên `3,840` ảnh robustness (`reports/phase8_robustness/`, `PHASE8_ROBUSTNESS_REPORT.md`).
- [x] **Phase 9 — Ánh xạ 43 lớp & Tra cứu Luật Giao thông Việt Nam:** Đủ 43 lớp (`36` direct, `6` partial, `1` unverified `class 30`), đối chiếu văn bản hiệu lực tại `2026-12-19`, không tự suy ra mức phạt (`data/gtsrb43/vietnamese_labels.json`, `PHASE9_VIETNAM_TRAFFIC_LAW_REPORT.md`).
- [x] **Phase 10 — Đánh giá Official Test (`12,630` ảnh) & Bàn giao:** Đánh giá một lần duy nhất cả 3 mô hình đóng băng trên đủ `12,630` ảnh / 43 lớp (`reports/phase10_final/`, `PHASE10_FINAL_EVALUATION_REPORT.md`, `FINAL_HANDOVER_CHECKLIST.md`).

---

## 2. Checklist tiêu chí bàn giao Phase 10 (Mục 3, 6, 7, 8, 9)

### 2.1. Dữ liệu & Đánh giá Official Test
- [x] Official Test đủ **`12,630` ảnh**, **`43` lớp** `0–42`, `0` ảnh thiếu.
- [x] `GT-final_test.csv` khớp 1-1 với `gtsrb_test_inventory.csv`.
- [x] `0` trùng SHA-256 và `0` trùng đường dẫn với tập train/validation/robustness.
- [x] Không train, không fine-tune, không chọn checkpoint/siêu tham số/preprocessing trên Official Test.
- [x] Không dùng ROI crop ground-truth, không augmentation, không horizontal flip.
- [x] Đánh giá thành công đủ 3 mô hình:
  - **Deep CNN:** `97.0863%` Acc | `95.6748%` F1-macro | `97.0348%` F1-weighted (`12,262/12,630`, `368` lỗi)
  - **HOG + LinearSVC:** `92.8583%` Acc | `92.1797%` F1-macro | `92.8316%` F1-weighted (`11,728/12,630`, `902` lỗi)
  - **MobileNetV2 (Thử nghiệm):** `58.2185%` Acc | `47.4073%` F1-macro | `57.9052%` F1-weighted (`7,353/12,630`, `5,277` lỗi)
- [x] Đo đầy đủ latency hai chế độ (Batch `n=12,630` và Single-image sau warm-up `n=150`), tách riêng thời gian tải model, preprocessing và inference trên CPU-only.

### 2.2. Hệ thống Streamlit & Bảo toàn Legacy58
- [x] Legacy58 (`app.py`, `labels.csv`, `traffic_sign_model.keras`, `best_traffic_sign_model.keras`) hoạt động độc lập, `0` thay đổi SHA-256, `git diff -- app.py` trống.
- [x] Trang GTSRB43 có đủ 3 mô hình (`Deep CNN` mặc định, `HOG + LinearSVC`, `MobileNetV2` thử nghiệm).
- [x] Upload ảnh, suy luận và hiển thị nhãn, ý nghĩa tiếng Việt, hướng dẫn lái xe, trạng thái tương đương (`direct` / `partial` / `unverified`).
- [x] Không tự suy ra mức phạt; `Class 30` giữ `unverified`; `HOG-SVM` không hiển thị confidence giả.
- [x] Chức năng mô phỏng Blur / Low Light / Noise trả ảnh mới trong bộ nhớ, không ghi đè ảnh gốc.
- [x] Không trộn nhãn Legacy58 (58 lớp) với GTSRB43 (43 lớp).

### 2.3. Kiểm thử, Mã nguồn & Bảo toàn Kho lưu trữ
- [x] `py_compile`: **34/34** tệp Python biên dịch sạch (`0` lỗi).
- [x] Toàn bộ test suite Phase 3–10: **46/46 PASS** (`0` fail, `0` skip, `0` error).
- [x] Đối chiếu SHA-256: **14/14** tệp lõi (4 Legacy58, 6 checkpoint/metadata GTSRB43, manifest decontaminated, `vietnamese_labels.json`, `GT-final_test.csv`, `gtsrb_test_inventory.csv`) khớp tuyệt đối trước và sau Phase 10.
- [x] Không sửa dữ liệu gốc, không ghi đè báo cáo Phase 3–9, không xóa artifact cũ.
- [x] Không chạy `git add .`, `git commit`, hay `git push`.

---

## 3. Danh mục tài sản bàn giao chính

### Báo cáo Markdown (thư mục gốc)
- `PHASE2_PLAN.md`
- `reports/DATASET_REPORT.md` & `reports/DUPLICATE_AUDIT_REPORT.md`
- `PHASE4_HOG_SVM_REPORT.md`
- `PHASE5_DEEP_CNN_REPORT.md` & `PHASE5_1_AUDIT_REPORT.md`
- `PHASE6_MOBILENETV2_REPORT.md`
- `PHASE7_STREAMLIT_REPORT.md`
- `PHASE8_ROBUSTNESS_REPORT.md`
- `PHASE9_VIETNAM_TRAFFIC_LAW_REPORT.md`
- `PHASE10_FINAL_EVALUATION_REPORT.md`
- `FINAL_HANDOVER_CHECKLIST.md`

### Artifacts Official Test Phase 10 (`reports/phase10_final/` — 13 tệp)
- `FINAL_MODEL_COMPARISON.csv`
- `FINAL_OFFICIAL_TEST_METRICS.json`
- `FINAL_LATENCY_REPORT.json`
- `FINAL_CLASSIFICATION_REPORT_hog_svm.csv`
- `FINAL_CLASSIFICATION_REPORT_deep_cnn.csv`
- `FINAL_CLASSIFICATION_REPORT_mobilenetv2.csv`
- `FINAL_CONFUSION_MATRIX_hog_svm.csv` & `FINAL_CONFUSION_MATRIX_hog_svm.png`
- `FINAL_CONFUSION_MATRIX_deep_cnn.csv` & `FINAL_CONFUSION_MATRIX_deep_cnn.png`
- `FINAL_CONFUSION_MATRIX_mobilenetv2.csv` & `FINAL_CONFUSION_MATRIX_mobilenetv2.png`
- `FINAL_CROSS_SPLIT_COMPARISON.png`

### Mô hình & Dữ liệu lõi (đã khóa SHA-256)
- Legacy58: `app.py`, `labels.csv`, `traffic_sign_model.keras`, `best_traffic_sign_model.keras`
- Phase 4: `models/gtsrb43/hog_svm/hog_svm_bundle.joblib`, `models/gtsrb43/hog_svm/hog_svm_metadata.json`
- Phase 5: `models/gtsrb43/deep_cnn/deep_cnn_best.keras`, `models/gtsrb43/deep_cnn/deep_cnn_last.keras`
- Phase 6: `models/gtsrb43/mobilenetv2/mobilenetv2_best.keras`, `models/gtsrb43/mobilenetv2/mobilenetv2_last.keras`
- Dữ liệu & Pháp luật: `data/processed/gtsrb43_track_split_seed42_decontaminated.csv`, `data/gtsrb43/vietnamese_labels.json`, `data/raw/gtsrb/GT-final_test.csv`, `data/manifests/gtsrb_test_inventory.csv`

---

## 4. Công bố Caveat bắt buộc khi bàn giao

1. **Phase 5.1 (`RandomContrast`):** Deep CNN checkpoint giữ cấu hình `RandomContrast.value_range=(0,255)` trên đầu vào `[0,1]` trong lúc huấn luyện; khi suy luận `training=False` tắt hoàn toàn augmentation.
2. **Phase 6 (MobileNetV2):** Độ chính xác Official Test `58.22%` / F1-macro `47.41%`; chỉ là mô hình thử nghiệm, không dùng làm mặc định.
3. **Phase 8 (Mô phỏng tổng hợp):** Biến đổi Blur / Low Light / Noise tổng hợp không thay thế dữ liệu ảnh đường phố thực tế.
4. **Phase 9 (Pháp luật Việt Nam):** Ánh xạ 43 lớp là tài liệu tham khảo học thuật, không phải tư vấn pháp lý hay công cụ kết luận xử phạt; chuyển giao thẩm quyền theo **Luật `118/2025/QH15`** được ghi nhận theo đúng mức độ xác minh tại `2026-12-19` (`QCVN 41:2024/BGTVT` vẫn còn hiệu lực).

---

## 5. Hướng dẫn chạy nhanh sau bàn giao (Windows PowerShell)

```powershell
Set-Location d:\xamp\KTHP_Thang\traffic-sign-recognition-app

# 1. Chạy ứng dụng Streamlit (gồm cả Legacy58 và trang GTSRB43 DT10)
.\.venv\Scripts\python.exe -m streamlit run app.py

# 2. Chạy toàn bộ test suite kiểm chứng (46 tests, Phase 3-10)
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

# 3. Tái lập đánh giá Phase 10 Official Test (chỉ đọc, không sửa checkpoint)
.\.venv\Scripts\python.exe scripts\evaluate_official_test.py --single-latency-samples 150
```

---

**Xác nhận dừng:** Phase 10 đã hoàn tất toàn bộ hạng mục. Chưa thực hiện commit/push Git; chờ xác nhận bàn giao từ người dùng.
