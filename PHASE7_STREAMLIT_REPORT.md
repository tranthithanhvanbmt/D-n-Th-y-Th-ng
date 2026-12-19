# PHASE 7 — STREAMLIT INTEGRATION & FINAL VERIFICATION REPORT (DT10)

**Ngày chốt kiểm thử:** `2026-12-19`  
**Thư mục dự án:** `d:\xamp\KTHP_Thang\traffic-sign-recognition-app`  
**Phân loại kết quả:** **PASS WITH CAVEAT**

---

## 1. Mục tiêu và kiến trúc tích hợp Phase 7

Phase 7 tích hợp nhánh **GTSRB43** (3 mô hình: **Deep CNN**, **HOG + LinearSVC**, **MobileNetV2**) vào ứng dụng Streamlit hiện có theo cơ chế **Streamlit multipage**, tách biệt hoàn toàn với luồng **Legacy58** gốc (`app.py`, `labels.csv`, `best_traffic_sign_model.keras`, `traffic_sign_model.keras`):

- **Trang gốc (Legacy58):** giữ nguyên 100% tại `app.py` (không sửa đổi).
- **Trang mới (GTSRB43 DT10):** `pages/1_GTSRB43_DT10.py` cung cấp 3 phân khu qua sidebar radio (`Giới thiệu`, `Nhận diện`, `Thử nghiệm điều kiện ảnh`).
- **Tách biệt module adapter:**
  - `src/gtsrb43/image_processing.py`: kiểm tra định dạng/kích thước ảnh upload (`.jpg`, `.jpeg`, `.png`, tối đa `15 MB`, tối đa `20,000,000` pixel), decode an toàn không mutate payload gốc; mô phỏng điều kiện ảnh trong bộ nhớ (`blur`, `low_light`, `noise`) luôn trả về ảnh `PIL.Image` mới và từ chối phép biến đổi không hợp lệ (ví dụ `horizontal_flip`).
  - `src/gtsrb43/model_loader.py`: nạp lười + cache (`@st.cache_resource` / `@st.cache_data`) riêng cho từng mô hình GTSRB43 và bảng nhãn 43 lớp; kiểm tra hợp đồng `class_id` `0..42`, kích thước đầu vào `(64, 64, 3)`, đầu ra 43 lớp, báo lỗi rõ ràng khi thiếu checkpoint/metadata và không fallback sang Legacy58 hay mô hình khác.
  - `src/gtsrb43/predictor.py`: adapter preprocessing và inference riêng theo từng mô hình:
    - **Deep CNN** (mặc định, `index=0`): RGB bilinear `64×64` `float32 / 255.0` → `[0, 1]`, trả về `score_type="softmax_probability"` kèm `confidence` và Top 3.
    - **HOG + LinearSVC**: grayscale (`L`) bilinear `64×64` → trích HOG bằng đúng cấu hình lưu trong bundle (`1764` đặc trưng `float32`) → `decision_function`, trả về `score_type="decision_score"`, `confidence=None` (không hiển thị confidence giả).
    - **MobileNetV2** (mô hình thử nghiệm): RGB bilinear `64×64` `float32 / 255.0` → `[0, 1]` (không scale 2 lần; layer nội tại `mobilenetv2_preprocess` tự ánh xạ sang `[-1, 1]`), trả về `score_type="softmax_probability"` kèm `confidence` và Top 3.
- **Mapping 43 lớp tách biệt:** `data/gtsrb43/vietnamese_labels.json` (`dataset_id="gtsrb43"`, đủ 43 mã `0–42`).

---

## 2. Kiểm tra riêng các yêu cầu Phase 7

| Hạng mục kiểm tra | Bằng chứng xác minh thực tế | Trạng thái |
|---|---|---|
| 3 phân khu GTSRB43 import và hoạt động | Import trực tiếp `pages/1_GTSRB43_DT10.py` thành công; đầy đủ `render_introduction`, `render_recognition`, `render_condition_demo`, `main`; đã qua browser smoke test trước đó. | PASS |
| Deep CNN được chọn mặc định | `MODEL_CHOICES` phần tử `index=0` là `("Deep CNN — mặc định (validation tốt nhất)", "deep_cnn")`; `st.selectbox(..., index=0)`. | PASS |
| Preprocessing riêng cho từng mô hình | Xác nhận trong `src/gtsrb43/predictor.py` và unit tests `test_deep_cnn_preprocessing_matches_training_helper`, `test_hog_preprocessing_uses_bundle_extractor_contract`, `test_mobile_preprocessing_stays_unit_range_and_not_double_scaled`. | PASS |
| HOG-SVM không hiển thị confidence giả | `predict_hog_svm` trả về `score_type="decision_score"`, `confidence=None`; UI hiển thị thông báo *"HOG-SVM không cung cấp xác suất hiệu chỉnh; không hiển thị confidence."* và cột điểm ghi rõ `"(decision score; không phải xác suất)"`. | PASS |
| Ảnh mô phỏng không ghi đè ảnh gốc | `simulate_image_condition` tạo bản sao RGB mới trong bộ nhớ (`is not original`), giữ nguyên pixel mảng ảnh gốc, không ghi ra đĩa; đã kiểm chứng bằng `test_condition_simulations_return_new_images_and_preserve_original`. | PASS |
| Thông số validation hiển thị trên UI khớp báo cáo | Đối chiếu trực tiếp `MODEL_DETAILS` với JSON Phase 4/5/6: HOG-SVM `92.0290% / 90.8060%`, Deep CNN `98.6715% / 98.2005%`, MobileNetV2 `53.9130% / 44.8877%` — khớp chính xác tới 4 chữ số thập phân. | PASS |
| Mapping 43 lớp `vietnamese_labels.json` | Đủ chính xác 43 `class_id` từ `0` đến `42`, `dataset_id="gtsrb43"`, `0` lớp thiếu `english_name` / `vietnamese_name` / `description_vi` / `sign_group` / `safety_warning_vi` / `legal_basis_status`. | PASS |
| Không bịa / không khẳng định thông tin pháp luật chưa xác minh | Cả 43/43 lớp đều có `legal_basis_vi: null` và `legal_basis_status: "Chưa xác minh căn cứ hoặc tương đương pháp luật Việt Nam."`; quét từ khóa văn bản/mức phạt (`Nghị định`, `Thông tư`, `QCVN`, `Điều`, `Khoản`, `phạt`, ...) trả về `0` kết quả; UI luôn kèm disclaimer rõ ràng. | PASS |
| Không trộn Legacy58 với GTSRB43 | `app.py` và `labels.csv` không bị chỉnh sửa; `model_loader.py` chỉ nạp 3 model trong `models/gtsrb43/`. | PASS |
| Không dùng official test hoặc tuning trên robustness | Không có tham chiếu tới `GTSRB_Final_Test_Images`, `GT-final_test.csv` hay manifest trong mã Phase 7; từ khóa `robustness` trong `1_GTSRB43_DT10.py` chỉ xuất hiện trong cảnh báo phân biệt demo trong bộ nhớ với đánh giá robustness chính thức Phase 8. | PASS |

---

### Final Verification

#### 1. Browser smoke test
- Đã hoàn tất và xác nhận từ phiên trước (không cần chạy lại do không phát sinh lỗi cần sửa):
  1. Streamlit tự tạo mục điều hướng **GTSRB43 DT10** từ `pages/1_GTSRB43_DT10.py`.
  2. Phân khu **Giới thiệu** mở bình thường.
  3. Phân khu **Nhận diện** mở bình thường, **Deep CNN** được chọn mặc định.
  4. Phân khu **Thử nghiệm điều kiện ảnh** (Blur / Low Light / Noise) mở bình thường.
  5. Trang mặc định **Legacy58** (`app.py`) giữ nguyên tiêu đề, uploader và phần Model details cũ.
  6. Server Streamlit đã được dừng sau smoke test; kiểm tra tiến trình hiện tại xác nhận không có tiến trình `python`/`pytest`/`streamlit` nào còn chạy.
- *Ghi chú môi trường kiểm thử:* Trong sandbox Windows của phiên kiểm thử chốt này, `streamlit.testing.v1.AppTest` bị treo ở luồng nền nên không chạy được lượt headless `AppTest` bổ sung; thay vào đó đã kiểm tra trực tiếp import module `pages/1_GTSRB43_DT10.py`, chạy cả 3 adapter dự đoán + `_prediction_rows` + kiểm tra khớp số liệu `MODEL_DETAILS` (toàn bộ PASS).

#### 2. Full test suite & Compile check
- **Python compile check (`python -m py_compile`):** **26 / 26** tệp Python (`app.py`, `pages/*.py`, `src/*.py`, `src/gtsrb43/*.py`, `scripts/*.py`, `tests/*.py`) biên dịch thành công (`EXIT=0`).
- **Unit & integration test suite (`python -m unittest discover -s tests -p "test_*.py" -v`):**
  - **Tổng số test:** `29`
  - **Passed:** `29`
  - **Failed:** `0`
  - **Skipped:** `0`
  - **Error:** `0`
  - **Thời gian chạy:** `9.399s`
  - Phân bổ theo từng phase:
    - Phase 3 (`tests/test_prepare_gtsrb.py`): `4 / 4` PASS
    - Phase 4 (`tests/test_hog_svm_pipeline.py`): `2 / 2` PASS
    - Phase 5 (`tests/test_deep_cnn_pipeline.py`): `6 / 6` PASS
    - Phase 6 (`tests/test_mobilenetv2_pipeline.py`): `6 / 6` PASS
    - Phase 7 + Legacy58 regression (`tests/test_streamlit_gtsrb43.py`): `11 / 11` PASS

#### 3. Legacy58 regression
- `test_model_files_exist_without_touching_legacy_files`: PASS.
- `test_legacy58_checkpoint_still_predicts_58_classes`: PASS — nạp `best_traffic_sign_model.keras` (`compile=False, safe_mode=True`), suy luận mảng `(1, 224, 224, 3)` cho đầu ra `(1, 58)` với tổng softmax xấp xỉ `1.0`.
- `git diff -- app.py labels.csv best_traffic_sign_model.keras traffic_sign_model.keras`: rỗng hoàn toàn.
- `LastWriteTime` của cả 4 tệp Legacy58 giữ nguyên `2026-12-03 10:24:08`.

#### 4. Git diff audit
- **`git status --short`:**
  - Tracked modified (`2` tệp): `M README.md`, `M requirements.txt`.
  - Deleted (`0` tệp): không có.
  - Untracked: `.gitignore`, `PHASE2_PLAN.md`, `PHASE4_HOG_SVM_REPORT.md`, `PHASE5_1_AUDIT_REPORT.md`, `PHASE5_DEEP_CNN_REPORT.md`, `PHASE6_MOBILENETV2_REPORT.md`, `PHASE7_STREAMLIT_REPORT.md`, `PROJECT_ANALYSIS.md`, `__pycache__/`, `data/`, `models/`, `pages/`, `reports/`, `scripts/`, `src/`, `tests/`.
- **`git diff --stat` / `git diff --name-status`:** chỉ có `README.md` (`+9/-1` dòng) và `requirements.txt` (`+5/-1` dòng).
- **`git diff -- app.py`:** rỗng (không thay đổi).
- **Xác minh nguồn gốc thay đổi `README.md` và `requirements.txt`:**
  - `README.md` (`LastWriteTime: 2026-12-18 00:04:51`): bổ sung mục `DT10 — GTSRB data and citation` từ **Phase 3** — **tồn tại từ trước, KHÔNG phải thay đổi của Phase 7**.
  - `requirements.txt` (`LastWriteTime: 2026-12-18 21:24:47`): bổ sung `scikit-learn`, `scikit-image`, `joblib`, `matplotlib` từ **Phase 4** — **tồn tại từ trước, KHÔNG phải thay đổi của Phase 7**.
- **Lưu ý nhỏ:** Thư mục untracked `__pycache__/` ở root chứa `app.cpython-312.pyc` sinh ra khi chạy `py_compile app.py` vì `.gitignore` chưa có quy tắc `__pycache__/`.
- **Trạng thái Git:** Không chạy `git add .`, không commit, không push.

#### 5. SHA-256 audit

| Nhóm | Tệp | SHA-256 hiện tại | Nguồn baseline để đối chiếu | Kết luận đối chiếu |
|---|---|---|---|---|
| Legacy58 | `app.py` | `804f4e1d9a1badaf10e08da8357c58864ebca182af73d1ebe6e84e4b5eb75e0e` | `PHASE5_DEEP_CNN_REPORT.md` | **KHỚP — KHÔNG ĐỔI** |
| Legacy58 | `traffic_sign_model.keras` | `629055fe10757aa97b689f139433c1aba77c3146d7287243fdb2bf7ab5089e28` | `reports/DATA_SOURCE_REVIEW.md`, `PHASE5_DEEP_CNN_REPORT.md` | **KHỚP — KHÔNG ĐỔI** |
| Legacy58 | `best_traffic_sign_model.keras` | `4cc69feba4b96b10776cb29062079eaa03ca09c908c5ff0a83dd090db8ded2c8` | `reports/DATA_SOURCE_REVIEW.md`, `PHASE5_DEEP_CNN_REPORT.md` | **KHỚP — KHÔNG ĐỔI** |
| Legacy58 | `labels.csv` | `b9ce4c747ab6db2f89f3700bbe7b4ea5991ebb88cf8ed55e6bc322828408eaaf` | *Không có chuỗi SHA-256 baseline trong các báo cáo `.md` trước* | **CHỈ XÁC NHẬN HASH HIỆN TẠI** *(bổ sung: `git diff -- labels.csv` rỗng, khớp 100% `HEAD:labels.csv` sau chuẩn hóa LF/CRLF, mtime `2026-12-03 10:24:08`)* |
| Phase 4 | `models/gtsrb43/hog_svm/hog_svm_bundle.joblib` | `95fa1aa682e011af9c44a57c17be5a20bfc6cbeb41c600a899ae449cdb3ec22a` | `PHASE5_DEEP_CNN_REPORT.md` | **KHỚP — KHÔNG ĐỔI** |
| Phase 4 | `models/gtsrb43/hog_svm/hog_svm_metadata.json` | `4c3e5ea0dccf2b1955615fdbce298f23eee6753f4cd1d130d48bc7f265dc1137` | `PHASE5_DEEP_CNN_REPORT.md` | **KHỚP — KHÔNG ĐỔI** |
| Phase 5 | `models/gtsrb43/deep_cnn/deep_cnn_best.keras` | `a982acf75ec2b52559cfd7816ca5b52ef0449012843d4e971307f32f8b1c1db8` | `PHASE5_DEEP_CNN_REPORT.md`, `PHASE5_1_AUDIT_REPORT.md` | **KHỚP — KHÔNG ĐỔI** |
| Phase 5 | `models/gtsrb43/deep_cnn/deep_cnn_last.keras` | `a982acf75ec2b52559cfd7816ca5b52ef0449012843d4e971307f32f8b1c1db8` | `PHASE5_DEEP_CNN_REPORT.md`, `PHASE5_1_AUDIT_REPORT.md` | **KHỚP — KHÔNG ĐỔI** |
| Phase 6 | `models/gtsrb43/mobilenetv2/mobilenetv2_best.keras` | `92032817e99ce1e6e87e54a37e1f3462e8d38712770a423bac17685c56e49eb3` | `PHASE6_MOBILENETV2_REPORT.md`, `mobilenetv2_training_metadata.json` | **KHỚP — KHÔNG ĐỔI** |
| Phase 6 | `models/gtsrb43/mobilenetv2/mobilenetv2_last.keras` | `d914b5e87363373928963c5b651c93268a6bce72511324f68d01e9018ecf53d0` | *Không có chuỗi SHA-256 baseline trong báo cáo/metadata Phase 6* | **CHỈ XÁC NHẬN HASH HIỆN TẠI** *(kích thước `23,770,182` bytes, mtime `2026-12-19 11:07:07` lúc kết thúc Phase 6)* |
| Dataset | `data/processed/gtsrb43_track_split_seed42_decontaminated.csv` | `d67b5745eeeab5fbd807faf59bafd033f2a456285295110da68bfd133778d761` | `PHASE4_HOG_SVM_REPORT.md`, `PHASE5_DEEP_CNN_REPORT.md`, `PHASE6_MOBILENETV2_REPORT.md` | **KHỚP — KHÔNG ĐỔI** |

#### 6. Dataset integrity
- Manifest `data/processed/gtsrb43_track_split_seed42_decontaminated.csv`:
  - SHA-256 trùng khớp baseline (`d67b5745eeeab5fbd807faf59bafd033f2a456285295110da68bfd133778d761`).
  - Tổng số dòng: `39,201` (`train=31,221`, `validation=4,140`, `robustness=3,840`).
  - `source`: chỉ chứa `['train']`.
  - Số lớp: `43` (`class_id` trong `[0, 42]`).

#### 7. Official test isolation
- Không có bất kỳ file nguồn nào của Phase 7 đọc hoặc tham chiếu tới `data/raw/gtsrb/GTSRB_Final_Test_Images/` hay `data/raw/gtsrb/GT-final_test.csv`.
- Official test (`12,630` ảnh) vẫn hoàn toàn cô lập và chưa được sử dụng trong Phase 7.
- Tập `robustness` (`3,840` ảnh) không được nạp hay sử dụng để tinh chỉnh mô hình trong Phase 7.

#### 8. Danh sách file mới và file sửa đổi trong Phase 7
- **File mới tạo thuộc Phase 7:**
  1. `pages/1_GTSRB43_DT10.py`
  2. `src/gtsrb43/image_processing.py`
  3. `src/gtsrb43/model_loader.py`
  4. `src/gtsrb43/predictor.py`
  5. `data/gtsrb43/vietnamese_labels.json`
  6. `tests/test_streamlit_gtsrb43.py`
  7. `PHASE7_STREAMLIT_REPORT.md` (tạo mới trong bước chốt kiểm thử này)
- **File cũ bị sửa trong Phase 7:** **Không có (`0` tệp)**. Các thay đổi trên `README.md` (Phase 3) và `requirements.txt` (Phase 4) đều tồn tại từ các phase trước. Không cần sửa thêm mã nguồn Phase 7 vì toàn bộ 29/29 test đều PASS.

---

## 3. Phân loại kết quả và các Caveat cần lưu ý

**Kết luận: `PASS WITH CAVEAT`**

Toàn bộ yêu cầu chức năng, kiểm thử biên dịch (`26/26`), unit/integration tests (`29/29`), cô lập Legacy58, cô lập official test/robustness và đối chiếu SHA-256 cho `9/9` tài sản có baseline đều **PASS**. Mức `WITH CAVEAT` được ghi nhận minh bạch cho các điểm sau:

1. **Thiếu baseline SHA-256 trong báo cáo trước cho 2 tệp:** `labels.csv` và `models/gtsrb43/mobilenetv2/mobilenetv2_last.keras` không có chuỗi SHA-256 được ghi trong các báo cáo `.md` trước đó nên chỉ ghi nhận được hash hiện tại (riêng `labels.csv` có bằng chứng bổ sung `git diff` rỗng và khớp `HEAD:labels.csv` sau chuẩn hóa LF/CRLF).
2. **Caveat kế thừa từ mô hình Phase 5.1 & Phase 6:**
   - Deep CNN mặc định giữ caveat `RandomContrast.value_range=(0, 255)` lúc training từ Phase 5.1 (không ảnh hưởng inference; đã ghi chú công khai trên UI).
   - MobileNetV2 đạt validation thấp (`53.91%` Acc / `44.89%` F1-macro) và được gắn nhãn rõ là mô hình thử nghiệm.
3. **Các ghi nhận kỹ thuật nhỏ không chặn phát hành:**
   - Trường metadata không hiển thị `official_dataset_reference` trong `data/gtsrb43/vietnamese_labels.json` (dòng 5) có chuỗi URL `?sectinotallow=gtsrb&subsectinotallow=dataset` (kế thừa từ `reports/DATA_SOURCE_REVIEW.md` dòng 60).
   - Chế độ "Thử nghiệm điều kiện ảnh" chỉ là mô phỏng minh họa trong bộ nhớ cho ảnh upload (Blur / Low Light / Noise), chưa phải đánh giá robustness định lượng của Phase 8; căn cứ pháp luật Việt Nam của cả 43 lớp đang ở trạng thái `Chưa xác minh` chờ Phase 9.
   - `Streamlit AppTest` bị treo trong sandbox Windows của phiên này nên phần xác minh UI dựa trên browser smoke test đã hoàn tất trước đó + kiểm tra import/adapter trực tiếp + 11 unit/integration test Phase 7.
   - `py_compile app.py` tạo thư mục untracked `__pycache__/app.cpython-312.pyc` ở root do `.gitignore` chưa có mẫu `__pycache__/`.

**Điểm dừng:** Phase 7 đã hoàn tất chốt kiểm thử. Chưa bắt đầu Phase 8; chờ người dùng xác nhận.
