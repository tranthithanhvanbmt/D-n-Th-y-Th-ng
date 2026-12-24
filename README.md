# Hệ thống Nhận diện Biển báo Giao thông & Cảnh báo Luật (DT10)

> **Kho lưu trữ:** `D-n-Th-y-Th-ng` (`https://github.com/tranthithanhvanbmt/D-n-Th-y-Th-ng.git`)  
> **Nhóm thực hiện — Nhóm 3 (Dự án DT10):**
> - **Nguyễn Hùng Ái**
> - **Đỗ Lâm Nhật Bình**
> - **Trương Kỳ Gia Bảo**

---

## 1. Giới thiệu tổng quan

Dự án **DT10** là ứng dụng web xây dựng bằng **Streamlit** phục vụ nhận diện ảnh biển báo giao thông và tra cứu thông tin quy định pháp luật giao thông Việt Nam tương ứng. Dự án hoàn thiện đầy đủ từ **Giai đoạn 1 đến Giai đoạn 10 (Phase 1–10)** với hai phân hệ chạy độc lập, **tuyệt đối không trộn lẫn mô hình hay bảng nhãn**:

1. **Phân hệ Legacy58 (trang chính `app.py`):** Ứng dụng nhận diện biển báo **58 lớp** gốc (kích thước ảnh đầu vào `224 × 224`, sử dụng `best_traffic_sign_model.keras` và `labels.csv`), đã được Việt hóa hoàn toàn giao diện và bảo toàn nguyên vẹn logic suy luận.
2. **Phân hệ GTSRB43 — DT10 (trang `pages/1_GTSRB43_DT10.py`):** Hệ thống nhận diện **43 lớp** biển báo (`class_id` `0–42`) huấn luyện và kiểm chứng khoa học trên tập dữ liệu **GTSRB** (đã khử rò rỉ theo track vật lý và đối chiếu trùng lặp SHA-256), tích hợp:
   - **3 mô hình độc lập:** Deep CNN (mặc định), HOG + LinearSVC, và MobileNetV2 (mô hình thử nghiệm).
   - **Mô phỏng suy giảm chất lượng ảnh trong bộ nhớ:** Ảnh mờ (**Blur**), thiếu sáng (**Low Light**) và nhiễu (**Noise**) mà không ghi đè ảnh gốc.
   - **Tra cứu ý nghĩa & Pháp luật Giao thông Việt Nam:** Ánh xạ kiểm chứng đủ 43/43 lớp theo **Luật Trật tự, an toàn giao thông đường bộ `36/2024/QH15`** (sửa đổi bởi **Luật `118/2025/QH15`**), **`QCVN 41:2024/BGTVT`** (Thông tư `51/2024/TT-BGTVT`) và **Nghị định `168/2024/NĐ-CP`** (sửa đổi bởi **Nghị định `238/2026/NĐ-CP`**).

---

## 2. Các tính năng chính

- **Tải ảnh và nhận diện nhanh:** Hỗ trợ tải lên ảnh biển báo (`.png`, `.jpg`, `.jpeg`), hiển thị kết quả dự đoán hàng đầu, bảng **Top 3 dự đoán** và thời gian xử lý.
- **So sánh đa mô hình GTSRB43:** Chuyển đổi linh hoạt giữa **Deep CNN**, **HOG + LinearSVC** (hiển thị *decision score*, không bịa xác suất tin cậy giả) và **MobileNetV2 (Thử nghiệm)**, mỗi mô hình giữ đúng quy trình tiền xử lý riêng.
- **Thử nghiệm suy giảm chất lượng ảnh:** Kéo thanh cường độ để mô phỏng **Blur / Low Light / Noise**, so sánh trực tiếp ảnh gốc và ảnh mô phỏng mà không làm thay đổi tệp gốc.
- **Cảnh báo & Đối chiếu Luật Giao thông Việt Nam:** Hiển thị tên biển tiếng Việt, ý nghĩa, hành vi bị cấm/hạn chế, việc người lái xe cần làm, mã hiệu biển báo Việt Nam (nếu đã xác minh), phân loại rõ mức độ tương đương (**Tương đương trực tiếp** `36` lớp · **Tương đương một phần** `6` lớp · **Chưa xác minh tương đương** `1` lớp là lớp `30` — Cảnh báo băng/tuyết), kèm liên kết tới cổng văn bản pháp luật chính thức. **Không tự động suy diễn mức phạt tiền từ ảnh.**

---

## 3. Kết quả đánh giá thực nghiệm (GTSRB43)

Các tập đánh giá đều hoàn toàn độc lập (`0` trùng SHA-256 và `0` rò rỉ track giữa `train`, `validation`, `robustness` và `Official Test`):

| Mô hình | Validation (`n=4,140`) Acc / F1-macro | Robustness sạch (`n=3,840`) Acc / F1-macro | Robustness TB 12 suy giảm (`n=3,840`) Acc / F1-macro | **Official Test (`n=12,630`) Acc / F1-macro** | Độ trễ 1 ảnh CPU (Median) | Vai trò |
|---|---:|---:|---:|---:|---:|---|
| **Deep CNN** (Phase 5) | `98.67%` / `98.20%` | `98.88%` / `98.32%` | `77.23%` / `76.48%` | **`97.09%` / `95.67%`** | `826.38 ms` *(batch `434.5 img/s`)* | **Mô hình mặc định** |
| **HOG + LinearSVC** (Phase 4) | `92.03%` / `90.81%` | `90.73%` / `86.33%` | `65.99%` / `60.69%` | `92.86%` / `92.18%` | **`1.35 ms`** | Baseline ổn định, nhanh nhất trên CPU |
| **MobileNetV2** (Phase 6) | `53.91%` / `44.89%` | `54.71%` / `44.01%` | `34.58%` / `25.73%` | `58.22%` / `47.41%` | `214.19 ms` | **Mô hình thử nghiệm** |

---

## 4. Công nghệ sử dụng

- **Ngôn ngữ & Môi trường:** Python `3.12`
- **Giao diện Web:** Streamlit
- **Học sâu & Học máy:** TensorFlow / Keras, scikit-learn, scikit-image, joblib
- **Xử lý ảnh & Dữ liệu:** Pillow (PIL), NumPy, Pandas, Matplotlib
- **Kiểm thử tự động:** `unittest` (**46/46** bài kiểm thử vượt qua từ Phase 3 đến Phase 10)

---

## 5. Cấu trúc thư mục dự án

```text
traffic-sign-recognition-app/
├── app.py                              # Trang chính Streamlit (Legacy58 — 58 lớp, giao diện tiếng Việt)
├── pages/
│   └── 1_GTSRB43_DT10.py               # Trang đa mô hình GTSRB43 + mô phỏng + tra cứu Luật VN
├── src/gtsrb43/                        # Mã nguồn lõi: tiền xử lý, mô hình, suy luận, độ bền, luật VN, đánh giá
├── scripts/                            # Các kịch bản kiểm kê, khử rò rỉ, huấn luyện & đánh giá Phase 3–10
├── tests/                              # 8 bộ kiểm thử tự động (46 tests PASS)
├── models/gtsrb43/                     # Checkpoint đã đóng băng: hog_svm/, deep_cnn/, mobilenetv2/
├── data/
│   ├── gtsrb43/vietnamese_labels.json  # Dữ liệu ánh xạ 43 lớp biển báo & văn bản pháp luật Việt Nam
│   ├── manifests/                      # Hồ sơ kiểm kê, kiểm chứng trùng lặp SHA-256
│   └── processed/                      # Tệp chia tập chuẩn không rò rỉ (decontaminated split seed 42)
├── reports/                            # Báo cáo Phase 3, biểu đồ EDA, kết quả Phase 4, 5, 6, 8, 10
├── best_traffic_sign_model.keras       # Checkpoint Legacy58 (58 lớp)
├── traffic_sign_model.keras            # Checkpoint Legacy58 gốc
├── labels.csv                          # Bảng nhãn 58 lớp cho phân hệ Legacy58
├── requirements.txt                    # Danh sách thư viện Python cần cài đặt
├── PHASE2_PLAN.md ... PHASE10_FINAL_EVALUATION_REPORT.md
├── FINAL_HANDOVER_CHECKLIST.md         # Bảng kiểm bàn giao dự án
└── README.md                           # Tài liệu hướng dẫn này
```

---

## 6. Hướng dẫn cài đặt và chạy cục bộ

### Yêu cầu hệ thống
- Python `3.11` hoặc `3.12` (đã kiểm chứng trên Windows 11, Python `3.12.10`, chạy được hoàn toàn trên CPU).

### Bước 1: Tải mã nguồn và tạo môi trường ảo

```powershell
git clone https://github.com/tranthithanhvanbmt/D-n-Th-y-Th-ng.git
cd D-n-Th-y-Th-ng
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Bước 2: Khởi chạy ứng dụng Streamlit

```powershell
streamlit run app.py
```

Sau khi chạy, mở trình duyệt tại `http://localhost:8501`:
- Trang mặc định là phân hệ **Nhận diện Biển báo Giao thông (Legacy58)**.
- Chọn **GTSRB43 DT10** ở thanh điều hướng bên trái để sử dụng 3 mô hình GTSRB43, mô phỏng ảnh suy giảm và tra cứu luật giao thông Việt Nam.

### Bước 3: Chạy bộ kiểm thử tự động (tùy chọn)

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 7. Tài liệu báo cáo theo từng giai đoạn

| Giai đoạn | Tài liệu báo cáo |
|---|---|
| Phase 1 — Phân tích hiện trạng | [PROJECT_ANALYSIS.md](./PROJECT_ANALYSIS.md) |
| Phase 2 — Kế hoạch kỹ thuật | [PHASE2_PLAN.md](./PHASE2_PLAN.md) |
| Phase 3 & 3.1 — Dữ liệu & Khử trùng lặp | [DATA_SOURCE_REVIEW.md](./reports/DATA_SOURCE_REVIEW.md) · [DATASET_REPORT.md](./reports/DATASET_REPORT.md) · [DUPLICATE_AUDIT_REPORT.md](./reports/DUPLICATE_AUDIT_REPORT.md) |
| Phase 4 — Baseline HOG + LinearSVC | [PHASE4_HOG_SVM_REPORT.md](./PHASE4_HOG_SVM_REPORT.md) |
| Phase 5 & 5.1 — Deep CNN & Audit | [PHASE5_DEEP_CNN_REPORT.md](./PHASE5_DEEP_CNN_REPORT.md) · [PHASE5_1_AUDIT_REPORT.md](./PHASE5_1_AUDIT_REPORT.md) |
| Phase 6 — MobileNetV2 (Thử nghiệm) | [PHASE6_MOBILENETV2_REPORT.md](./PHASE6_MOBILENETV2_REPORT.md) |
| Phase 7 — Tích hợp Streamlit | [PHASE7_STREAMLIT_REPORT.md](./PHASE7_STREAMLIT_REPORT.md) |
| Phase 8 — Đánh giá độ bền (Robustness) | [PHASE8_ROBUSTNESS_REPORT.md](./PHASE8_ROBUSTNESS_REPORT.md) |
| Phase 9 — Ánh xạ Luật Giao thông Việt Nam | [PHASE9_VIETNAM_TRAFFIC_LAW_REPORT.md](./PHASE9_VIETNAM_TRAFFIC_LAW_REPORT.md) |
| Phase 10 — Đánh giá Official Test & Bàn giao | [PHASE10_FINAL_EVALUATION_REPORT.md](./PHASE10_FINAL_EVALUATION_REPORT.md) · [FINAL_HANDOVER_CHECKLIST.md](./FINAL_HANDOVER_CHECKLIST.md) |

---

## 8. Lưu ý khoa học & Giới hạn hệ thống

- **Phạm vi phân loại ảnh:** Hệ thống thực hiện **phân loại một ảnh biển báo đã cắt**, chưa tích hợp bộ phát hiện vị trí biển báo trong khung hình toàn cảnh ngoài đường.
- **Lưu ý Phase 5.1 (`RandomContrast`):** Checkpoint Deep CNN được huấn luyện với `RandomContrast.value_range=(0,255)` trên đầu vào đã chuẩn hóa `[0,1]`; quá trình suy luận tắt hoàn toàn augmentation (`training=False`) và đạt `97.09%` trên Official Test.
- **MobileNetV2 chỉ mang tính thử nghiệm:** Độ chính xác thấp (`58.22%` Official Test) do giới hạn huấn luyện trên CPU ở độ phân giải `64×64`, chỉ dùng để đối chứng học thuật.
- **Ảnh mô phỏng ≠ ảnh thực tế ngoài đường:** Các phép biến đổi Blur / Low Light / Noise chỉ mô phỏng toán học trong bộ nhớ, không thay thế điều kiện thực địa phức tạp.
- **Tài liệu pháp luật chỉ mang tính tham khảo:** Thông tin pháp luật Việt Nam (kiểm tra hiệu lực ngày `2026-12-19`) không phải tư vấn pháp lý và không dùng để kết luận vi phạm hay xử phạt hành chính tự động.

---

## 9. Nguồn dữ liệu GTSRB và Trích dẫn học thuật

Ảnh gốc của bộ dữ liệu **GTSRB** (`data/raw/gtsrb/`) và lưới ảnh mẫu cục bộ (`reports/figures/gtsrb_sample_images.png`) được giữ trên máy cục bộ và **không phân phối lại trên GitHub** do chưa xác nhận giấy phép phân phối lại ảnh gốc (xem chi tiết tại [DATA_SOURCE_REVIEW.md](./reports/DATA_SOURCE_REVIEW.md)).

- **Nguồn dữ liệu chính thức:** [Trang chuẩn GTSRB](https://benchmark.ini.rub.de/gtsrb_dataset.html) và [Kho lưu trữ chính thức](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html).
- **Trích dẫn bắt buộc:** Johannes Stallkamp, Marc Schlipsing, Jan Salmen, and Christian Igel. *"The German Traffic Sign Recognition Benchmark: A multi-class classification competition."* *IEEE International Joint Conference on Neural Networks (IJCNN)*, trang 1453–1460, 2011.
- **Ghi nhận nền tảng mở rộng:** Khung ứng dụng Streamlit Legacy58 ban đầu được kế thừa từ mẫu mã nguồn mở `traffic-sign-recognition-app` và được **Nhóm 3 (Nguyễn Hùng Ái, Đỗ Lâm Nhật Bình, Trương Kỳ Gia Bảo)** phát triển mở rộng toàn diện thành hệ thống **DT10** từ Phase 1 đến Phase 10.

---

## 10. Giải thích thuật ngữ và từ viết tắt

| Viết tắt | Tên đầy đủ | Ý nghĩa ngắn gọn trong dự án |
|---|---|---|
| **DT10** | Đề tài 10 | Hệ thống Nhận diện Biển báo Giao thông & Cảnh báo Luật. |
| **GTSRB / GTSRB43** | *German Traffic Sign Recognition Benchmark* | Bộ dữ liệu chuẩn biển báo giao thông Đức gồm 43 lớp (`0–42`). |
| **Legacy58** | Hệ thống cũ 58 lớp | Phân hệ ứng dụng gốc (`app.py`, 58 lớp), tách biệt hoàn toàn với GTSRB43. |
| **EDA / GT / ROI** | *Exploratory Data Analysis* / *Ground Truth* / *Region of Interest* | Phân tích khám phá dữ liệu / Nhãn chuẩn đối chiếu / Vùng tọa độ biển báo. |
| **SHA-256** | *Secure Hash Algorithm 256-bit* | Mã băm kiểm tra toàn vẹn tệp và phát hiện ảnh trùng lặp từng byte. |
| **HOG / LinearSVC** | *Histogram of Oriented Gradients* / *Linear Support Vector Classification* | Đặc trưng hướng cạnh kết hợp bộ phân loại SVM tuyến tính (Phase 4). |
| **Deep CNN** | *Deep Convolutional Neural Network* | Mạng nơ-ron tích chập sâu — mô hình nhận diện mặc định của dự án (Phase 5). |
| **MobileNetV2** | *Mobile Network v2* | Mạng CNN nhẹ dùng để thử nghiệm học chuyển giao (Phase 6 — Thử nghiệm). |
| **Acc / P / R / F1** | *Accuracy* / *Precision* / *Recall* / *F1-score* | Các chỉ số đánh giá độ chính xác, độ phủ và điểm cân bằng (`macro` / `weighted`). |
| **CM / E2E / p95** | *Confusion Matrix* / *End-to-End* / Phân vị 95% | Ma trận nhầm lẫn `43×43` / Tổng thời gian xử lý trọn gói / Ngưỡng độ trễ 95%. |
| **QCVN / QH15 / NĐ-CP / TT-BGTVT** | Quy chuẩn kỹ thuật quốc gia / Quốc hội XV / Nghị định Chính phủ / Thông tư Bộ GTVT | Hệ thống văn bản pháp luật Việt Nam được đối chiếu (`QCVN 41:2024/BGTVT`, Luật `36/2024/QH15`, Luật `118/2025/QH15`, Nghị định `168/2024/NĐ-CP`, Nghị định `238/2026/NĐ-CP`). |
| **P. / DP. / W. / R. / I.** | Nhóm mã biển báo Việt Nam | Biển cấm (`P.`), hết cấm (`DP.`), nguy hiểm (`W.`), hiệu lệnh (`R.`) và chỉ dẫn (`I.`). |
