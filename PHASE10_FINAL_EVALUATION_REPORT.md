# PHASE 10 — FINAL EVALUATION & PROJECT HANDOVER REPORT (DT10 — GTSRB43)

**Dự án:** DT10 — Hệ thống Nhận diện Biển báo Giao thông & Cảnh báo Luật  
**Ngày hoàn tất:** `2026-12-19`  
**Thư mục dự án:** `d:\xamp\KTHP_Thang\traffic-sign-recognition-app`  
**Trạng thái Phase 10 (6/6 tiêu chí Mục 9):** **PASS**  
**Trạng thái bàn giao tổng thể DT10:** **PASS WITH CAVEAT** *(đạt trọn vẹn 6/6 điều kiện hoàn thành Phase 10 trên Official Test 12.630 ảnh, 46/46 test PASS, 34/34 `py_compile` PASS, 14/14 SHA-256 khớp tuyệt đối, bảo toàn Legacy58; kế thừa và công bố minh bạch 4 caveat kỹ thuật/pháp lý từ Phase 5.1, Phase 6, Phase 8 và Phase 9).*

---

## 1. Tổng hợp toàn bộ hành trình dự án DT10 (Phase 3 – Phase 10)

| Giai đoạn | Mục tiêu chính | Kết quả then chốt & Tài liệu báo cáo | Trạng thái |
|---|---|---|---|
| **Phase 3** | Chuẩn hóa, kiểm kê GTSRB43 (`39,209` ảnh train, `12,630` ảnh Official Test), kiểm tra độ phân giải, phân bố 43 lớp | Phát hiện cấu trúc track 30 ảnh/biển vật lý; khóa hoàn toàn Official Test cho Phase 10 (`DATASET_REPORT.md`) | PASS |
| **Phase 3.1** | Audit trùng lặp SHA-256 và khử rò rỉ (decontamination) | Loại 8 ảnh trùng hash phát sinh rò rỉ; tạo manifest chuẩn `gtsrb43_track_split_seed42_decontaminated.csv` (`train=31,221`, `validation=4,140`, `robustness=3,840`; `0` rò rỉ track/hash; `0` trùng với Official Test) (`DUPLICATE_AUDIT_REPORT.md`) | PASS |
| **Phase 4** | Baseline cổ điển **HOG + LinearSVC** (`C=0.1`, 1.764 đặc trưng HOG trên ảnh xám `64×64`) | Validation Acc `92.0290%`, F1-macro `90.8060%`, F1-weighted `91.7623%`; dùng `decision_score` (không confidence giả) (`PHASE4_HOG_SVM_REPORT.md`) | PASS |
| **Phase 5 & 5.1** | **Deep CNN 43 lớp** (904.075 tham số, RGB `64×64 [0,1]`, best epoch 12) + Audit checkpoint độc lập | Validation Acc `98.6715%`, F1-macro `98.2005%`, F1-weighted `98.6542%`; phát hiện caveat `RandomContrast.value_range=(0,255)` lúc huấn luyện (suy luận tắt augmentation) (`PHASE5_DEEP_CNN_REPORT.md`, `PHASE5_1_AUDIT_REPORT.md`) | PASS WITH CAVEAT |
| **Phase 6** | **MobileNetV2 Transfer Learning** (2.427.499 tham số, RGB `64×64` + layer `mobilenetv2_preprocess` `[-1,1]`, best epoch 18) | Validation Acc `53.9130%`, F1-macro `44.8877%`, F1-weighted `52.7309%`; phân loại nghiêm ngặt là **mô hình thử nghiệm** (`PHASE6_MOBILENETV2_REPORT.md`) | PASS WITH CAVEAT |
| **Phase 7** | Tích hợp ứng dụng Streamlit đa trang (`pages/1_GTSRB43_DT10.py`), cô lập hoàn toàn với Legacy58 (`app.py`) | Đủ 3 mô hình GTSRB43 (Deep CNN mặc định), mô phỏng Blur / Low Light / Noise không ghi đè ảnh gốc, smoke test trình duyệt đạt (`PHASE7_STREAMLIT_REPORT.md`) | PASS WITH CAVEAT |
| **Phase 8** | Đánh giá độ bền (Robustness) trên `3,840` ảnh × 13 điều kiện (Clean, 3 Blur, 3 Low Light, 3 Noise, 3 Kết hợp) | Deep CNN dẫn đầu cả Clean (`98.88%`) và trung bình 12 điều kiện suy giảm (`77.23%` Acc / `76.48%` F1-m); HOG-SVM ưu thế tốc độ CPU (`5.44 ms` single median) và ổn định dưới nhiễu mạnh/sáng yếu cực đoan; MobileNetV2 suy giảm mạnh (`34.58%`) (`PHASE8_ROBUSTNESS_REPORT.md`) | PASS WITH CAVEAT |
| **Phase 9** | Ánh xạ 43 lớp GTSRB43 sang thông tin biển báo & pháp luật Việt Nam có kiểm chứng (`2026-12-19`) | `36` trực tiếp (`direct`), `6` một phần (`partial`: `10, 16, 21, 27, 32, 42`), `1` chưa xác minh (`unverified`: `30`); đối chiếu Luật `36/2024/QH15`, Luật `118/2025/QH15`, Thông tư `51/2024/TT-BGTVT` (`QCVN 41:2024/BGTVT`), Nghị định `168/2024/NĐ-CP`, Nghị định `238/2026/NĐ-CP`; cấm suy diễn mức phạt tự động (`PHASE9_VIETNAM_TRAFFIC_LAW_REPORT.md`) | PASS WITH CAVEAT |
| **Phase 10** | **Đánh giá cuối cùng trên Official Test (`12,630` ảnh) & Bàn giao dự án** | Deep CNN `97.0863%` Acc / `95.6748%` F1-m; HOG-SVM `92.8583%` / `92.1797%`; MobileNetV2 `58.2185%` / `47.4073%`; hoàn thiện đủ 13 artifact + 2 báo cáo bàn giao | **PASS** *(tổng thể: PASS WITH CAVEAT)* |

---

## 2. Kiểm tra trước đánh giá trên Official Test (Pre-Evaluation Audit)

Trước khi chạy suy luận trên Official Test, module `src/gtsrb43/official_test_evaluation.py` và bộ test `tests/test_official_test_evaluation.py` đã xác minh toàn bộ điều kiện bất biến:

| Hạng mục kiểm tra | Giá trị đo được | Trạng thái |
|---|---|---|
| Nguồn ground-truth Official Test | `data/raw/gtsrb/GT-final_test.csv` (`sep=';'`), SHA-256 `58a660fab5465cce66d7334eb9422ae09ed16186ad4500766b59b5a077a1c12f` | PASS |
| Đối chiếu `GT-final_test.csv` với `gtsrb_test_inventory.csv` | Khớp tuyệt đối 1-1 cả thứ tự `Filename` và `ClassId` trên cả `12,630` dòng (`71aee9dc23ee533e9d9843db32cbfda78c9cbc203afde6fb6540c9bde0441e99`) | PASS |
| Số ảnh thực tế trong `GTSRB_Final_Test_Images/` | **`12,630` tệp `.ppm`**, `0` tệp thiếu | PASS |
| Số lớp và thứ tự nhãn | Đủ **43 lớp** liên tục `0–42`; số ảnh/lớp từ `60` (lớp `0, 19, 27, 32, 37, 41`) đến `750` (lớp `2`) | PASS |
| Trùng SHA-256 giữa Official Test và manifest dev (`train/val/robustness`) | **`0` ảnh trùng** | PASS |
| Trùng đường dẫn giữa Official Test và manifest dev | **`0` đường dẫn trùng** | PASS |
| Khóa sử dụng Official Test | Không train, không fine-tune, không chọn checkpoint, không chỉnh siêu tham số hay preprocessing | PASS |
| Quy ước đọc ảnh & tiền xử lý | Đọc trực tiếp toàn bộ ảnh `.ppm` (**không cắt theo tọa độ ROI ground-truth** `Roi.X1..Y2`, nhất quán với train/val/robustness theo `PHASE2_PLAN.md` Mục 7); **tắt augmentation (`training=False`)**; **không horizontal flip** | PASS |
| Tải lại & kiểm tra hợp đồng 3 checkpoint | `hog_svm_bundle.joblib` (`1,764` đặc trưng, 43 lớp `0–42`, `decision_score`); `deep_cnn_best.keras` (input `[0.0, 1.0]`, max softmax row error `2.98e-07`); `mobilenetv2_best.keras` (input `[0.0, 1.0]` → nội bộ `mobilenetv2_preprocess` `[-1, 1]`, max softmax row error `2.38e-07`) | PASS |

---

## 3. Kết quả đánh giá ba mô hình trên Official Test (`n = 12,630`)

### 3.1. Bảng tổng hợp metrics trên Official Test

| Mô hình | Score semantics | Accuracy | Precision (macro) | Precision (weighted) | Recall (macro) | Recall (weighted) | F1-macro | F1-weighted | Đúng / Tổng (Sai) | Lớp F1=100% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HOG + LinearSVC** (Phase 4) | `decision_score` *(không confidence giả)* | `92.8583%` | `92.5431%` | `92.9160%` | `91.9956%` | `92.8583%` | `92.1797%` | `92.8316%` | `11,728 / 12,630` (`902`) | `0` |
| **Deep CNN** (Phase 5 — Mặc định) | `softmax_probability` | **`97.0863%`** | **`96.2330%`** | **`97.2130%`** | **`95.7365%`** | **`97.0863%`** | **`95.6748%`** | **`97.0348%`** | **`12,262 / 12,630` (`368`)** | **`3`** (`16, 19, 29`) |
| **MobileNetV2** (Phase 6 — Thử nghiệm) | `softmax_probability` | `58.2185%` | `48.2537%` | `58.6161%` | `47.7182%` | `58.2185%` | `47.4073%` | `57.9052%` | `7,353 / 12,630` (`5,277`) | `0` |

### 3.2. Phân tích sai số, lớp mạnh nhất / yếu nhất và cặp dễ nhầm

#### A. Deep CNN (`97.0863%` Accuracy | `95.6748%` F1-macro | `368` lỗi)
- **Điểm mạnh:** Đạt `F1 >= 95%` trên **34/43 lớp**, trong đó 3 lớp đạt **F1 = 100.00%** (`16` Cấm xe tải >3,5t `n=150`; `29` Xe đạp cắt ngang `n=90`; `19` Ngoặt nguy hiểm bên trái `n=60`), và nhóm tốc độ trọng yếu (`1, 2, 4, 7, 8, 9, 10, 15`) đều đạt `97.37% – 99.76%` F1.
- **5 lớp yếu nhất (theo F1):**
  1. **Class 27 (`Pedestrians`, `n=60`)**: `P=96.77%`, `R=50.00%`, `F1=65.93%` — toàn bộ `30` ảnh lỗi (tương đương đúng 1 track 30 khung hình) bị dự đoán thành **Class 11 (`Right-of-way at the next intersection`)**.
  2. **Class 21 (`Double curve`, `n=90`)**: `P=79.12%`, `R=80.00%`, `F1=79.56%` — `18` ảnh bị nhầm thành `38 (Keep right)` và chịu `18` dương tính giả từ `18 (General caution)`.
  3. **Class 41 (`End of no passing`, `n=60`)**: `P=75.00%`, `R=100.00%`, `F1=85.71%` — recall đạt tuyệt đối nhưng nhận `17` dương tính giả từ `12 (Priority road)`.
  4. **Class 17 (`No entry`, `n=360`)**: `P=100.00%`, `R=79.72%`, `F1=88.72%` — bị nhầm `30` ảnh sang `12 (Priority road)` và `20` ảnh sang `14 (Stop)`. Đáng chú ý, trên riêng lớp 17, cả HOG-SVM (`99.02%`) và MobileNetV2 (`92.90%`) đều cao hơn Deep CNN, gợi ý ảnh hưởng từ sự khác biệt độ tương phản/chiếu sáng của một vài track thực tế kết hợp caveat `RandomContrast` khi huấn luyện Deep CNN.
  5. **Class 20 (`Dangerous curve to the right`, `n=90`)**: `P=81.82%`, `R=100.00%`, `F1=90.00%`.
- **Top 5 cặp nhầm lẫn của Deep CNN:** `17 → 12` (`30`), `27 → 11` (`30`), `3 → 5` (`24`), `12 → 13` (`21`), `17 → 14` (`20`).

#### B. HOG + LinearSVC (`92.8583%` Accuracy | `92.1797%` F1-macro | `902` lỗi)
- **Điểm mạnh:** Khái quát hóa cực kỳ ổn định nhờ đặc trưng hướng biên (edge orientation) ít nhạy với lệch màu/sáng và điều chuẩn tuyến tính `C=0.1`. Đạt rất cao ở nhóm biển có hình học đặc trưng: `13 Yield` (`99.79%`), `16 Vehicles >3.5t` (`99.33%`), `36 Go straight or right` (`99.17%`), `12 Priority road` (`99.13%`), `17 No entry` (`99.02%`) — thậm chí vượt Deep CNN trên 11 lớp (`12, 13, 14, 17, 20, 21, 27, 36, 37, 38, 40`).
- **5 lớp yếu nhất (theo F1):** `30 Beware of ice/snow` (`79.48%`), `26 Traffic signals` (`81.38%`), `41 End of no passing` (`81.42%`), `5 Speed limit 80` (`82.93%`), `6 End of speed limit 80` (`84.70%`).
- **Top 5 cặp nhầm lẫn của HOG-SVM:** Hầu hết tập trung ở nhóm biển tròn giới hạn tốc độ có chữ số gần giống nhau về phân bố gradient: `1 (30) → 2 (50)` (`59`), `2 (50) → 5 (80)` (`42`), `5 (80) → 2 (50)` (`37`), `1 (30) → 5 (80)` (`30`), `3 (60) → 2 (50)` (`27`).

#### C. MobileNetV2 (`58.2185%` Accuracy | `47.4073%` F1-macro | `5,277` lỗi — Thử nghiệm)
- **Đánh giá trung thực:** Dù đạt cao hơn nhẹ so với Validation (`53.91%`), độ chính xác vẫn rất thấp (`58.22%`, `5,277` ảnh sai), kém Deep CNN tới `-38.87` điểm phần trăm Accuracy và `-48.27` điểm phần trăm F1-macro.
- **Phân hóa rõ theo độ sắc nét hình dạng:** Nhận diện tương đối ổn các biển hình học lớn, độ tương phản cao (`15 No vehicles 96.84%`, `13 Yield 93.39%`, `17 No entry 92.90%`, `12 Priority road 91.85%`, `14 Stop 87.50%`), nhưng sụp đổ hoàn toàn trên nhóm biểu tượng nhỏ và lớp ít mẫu (`27 Pedestrians 1.80%`, `22 Bumpy road 2.13%`, `37 Go straight or left 7.30%`, `28 Children crossing 12.44%`, `0 Speed limit 20 12.60%`).
- **Top 5 cặp nhầm lẫn:** `1 → 2` (`197`), `2 → 1` (`127`), `5 → 2` (`111`), `2 → 4` (`110`), `3 → 1` (`108`). Nguyên nhân chính là backbone ImageNet đông cứng ở Stage 1 và fine-tune nông trên ảnh độ phân giải nhỏ `64×64` trong ngân sách CPU.

### 3.3. Bảng chi tiết F1-score và Recall cho đủ 43 lớp (`0–42`) trên Official Test

| ID | Support | HOG-SVM F1 | Deep CNN F1 | MobileNetV2 F1 | Deep CNN Recall | Tên gốc GTSRB |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 60 | 88.14% | 95.24% | 12.60% | 100.00% | Speed limit (20 km/h) |
| 1 | 720 | 86.94% | 99.10% | 51.98% | 98.89% | Speed limit (30 km/h) |
| 2 | 750 | 86.31% | 98.08% | 44.16% | 98.67% | Speed limit (50 km/h) |
| 3 | 450 | 85.43% | 96.15% | 30.79% | 94.44% | Speed limit (60 km/h) |
| 4 | 660 | 95.76% | 99.08% | 60.74% | 98.18% | Speed limit (70 km/h) |
| 5 | 630 | 82.93% | 96.43% | 51.38% | 98.57% | Speed limit (80 km/h) |
| 6 | 150 | 84.70% | 93.16% | 74.42% | 95.33% | End of speed limit (80 km/h) |
| 7 | 450 | 90.87% | 98.89% | 51.73% | 98.67% | Speed limit (100 km/h) |
| 8 | 450 | 89.17% | 97.37% | 50.76% | 98.67% | Speed limit (120 km/h) |
| 9 | 480 | 95.73% | 99.69% | 71.19% | 99.58% | No passing |
| 10 | 660 | 97.38% | 99.47% | 75.53% | 98.94% | No passing for vehicles over 3.5 metric tons |
| 11 | 420 | 91.72% | 96.44% | 47.19% | 100.00% | Right-of-way at the next intersection |
| 12 | 690 | 99.13% | 94.43% | 91.85% | 93.33% | Priority road |
| 13 | 720 | 99.79% | 97.96% | 93.39% | 99.86% | Yield |
| 14 | 270 | 97.59% | 96.43% | 87.50% | 100.00% | Stop |
| 15 | 210 | 96.97% | 99.76% | 96.84% | 99.52% | No vehicles |
| 16 | 150 | 99.33% | **100.00%** | 71.70% | 100.00% | Vehicles over 3.5 metric tons prohibited |
| 17 | 360 | 99.02% | 88.72% | 92.90% | 79.72% | No entry |
| 18 | 390 | 96.03% | 96.16% | 58.45% | 93.08% | General caution |
| 19 | 60 | 93.75% | **100.00%** | 24.66% | 100.00% | Dangerous curve to the left |
| 20 | 90 | 92.13% | 90.00% | 31.68% | 100.00% | Dangerous curve to the right |
| 21 | 90 | 92.40% | 79.56% | 31.28% | 80.00% | Double curve |
| 22 | 120 | 89.36% | 94.27% | 2.13% | 89.17% | Bumpy road |
| 23 | 150 | 85.41% | 98.36% | 20.28% | 100.00% | Slippery road |
| 24 | 90 | 92.74% | 97.21% | 21.38% | 96.67% | Road narrows on the right |
| 25 | 480 | 91.22% | 97.52% | 38.75% | 98.12% | Road work |
| 26 | 180 | 81.38% | 99.17% | 41.72% | 100.00% | Traffic signals |
| 27 | 60 | 86.21% | 65.93% | 1.80% | 50.00% | Pedestrians |
| 28 | 150 | 89.66% | 97.37% | 12.44% | 98.67% | Children crossing |
| 29 | 90 | 86.02% | **100.00%** | 23.90% | 100.00% | Bicycles crossing |
| 30 | 150 | 79.48% | 93.43% | 38.36% | 90.00% | Beware of ice/snow |
| 31 | 270 | 94.35% | 98.13% | 70.63% | 97.41% | Wild animals crossing |
| 32 | 60 | 95.73% | 98.36% | 75.91% | 100.00% | End of all speed and passing limits |
| 33 | 210 | 97.22% | 99.28% | 27.01% | 98.57% | Turn right ahead |
| 34 | 120 | 98.35% | 99.59% | 36.21% | 100.00% | Turn left ahead |
| 35 | 390 | 97.66% | 98.84% | 53.23% | 98.72% | Ahead only |
| 36 | 120 | 99.17% | 98.77% | 25.87% | 100.00% | Go straight or right |
| 37 | 60 | 98.33% | 96.72% | 7.30% | 98.33% | Go straight or left |
| 38 | 690 | 98.99% | 97.94% | 73.32% | 100.00% | Keep right |
| 39 | 90 | 97.30% | 99.44% | 44.21% | 98.89% | Keep left |
| 40 | 90 | 97.83% | 94.86% | 62.30% | 92.22% | Roundabout mandatory |
| 41 | 60 | 81.42% | 85.71% | 25.21% | 100.00% | End of no passing |
| 42 | 90 | 84.71% | 91.02% | 33.85% | 84.44% | End of no passing for vehicles over 3.5 metric tons |

*(Chi tiết đầy đủ Precision, Recall, F1, Support và ma trận nhầm lẫn `43×43` được lưu riêng tại `reports/phase10_final/FINAL_CLASSIFICATION_REPORT_*.csv`, `FINAL_CONFUSION_MATRIX_*.csv`, `FINAL_CONFUSION_MATRIX_*.png`.)*

---

## 4. So sánh tách bạch giữa Validation, Robustness và Official Test

*Quy tắc khoa học: Mỗi tập dữ liệu dưới đây hoàn toàn độc lập (`0` trùng hash/track), được báo cáo tách rời nhau; không gộp chung kết quả và không gọi Robustness là Official Test.*

| Mô hình | Tập đánh giá (Độc lập) | Số ảnh | Accuracy | F1-macro | F1-weighted | Chênh lệch Official Test vs Validation |
|---|---|---:|---:|---:|---:|---|
| **HOG + LinearSVC** | Validation (Phase 4) | 4,140 | `92.0290%` | `90.8060%` | `91.7623%` | — |
| **HOG + LinearSVC** | Robustness Clean (Phase 8) | 3,840 | `90.7292%` | `86.3328%` | `90.1689%` | — |
| **HOG + LinearSVC** | Robustness Mean 12 Degradations (Phase 8) | 3,840 | `65.9939%` | `60.6930%` | `64.2745%` | — |
| **HOG + LinearSVC** | **Official Test (Phase 10)** | **12,630** | **`92.8583%`** | **`92.1797%`** | **`92.8316%`** | Acc `+0.8293 pp`, F1-m `+1.3737 pp` |
| **Deep CNN** | Validation (Phase 5) | 4,140 | `98.6715%` | `98.2005%` | `98.6542%` | — |
| **Deep CNN** | Robustness Clean (Phase 8) | 3,840 | `98.8802%` | `98.3236%` | `98.8718%` | — |
| **Deep CNN** | Robustness Mean 12 Degradations (Phase 8) | 3,840 | `77.2309%` | `76.4845%` | `79.0358%` | — |
| **Deep CNN** | **Official Test (Phase 10)** | **12,630** | **`97.0863%`** | **`95.6748%`** | **`97.0348%`** | Acc `-1.5852 pp`, F1-m `-2.5257 pp` |
| **MobileNetV2 (Exp.)** | Validation (Phase 6) | 4,140 | `53.9130%` | `44.8877%` | `52.7309%` | — |
| **MobileNetV2 (Exp.)** | Robustness Clean (Phase 8) | 3,840 | `54.7135%` | `44.0113%` | `54.0911%` | — |
| **MobileNetV2 (Exp.)** | Robustness Mean 12 Degradations (Phase 8) | 3,840 | `34.5768%` | `25.7261%` | `33.0468%` | — |
| **MobileNetV2 (Exp.)** | **Official Test (Phase 10)** | **12,630** | **`58.2185%`** | **`47.4073%`** | **`57.9052%`** | Acc `+4.3055 pp`, F1-m `+2.5196 pp` |

**Biểu đồ so sánh trực quan:** `reports/phase10_final/FINAL_CROSS_SPLIT_COMPARISON.png`

### Giải thích khoa học cho sự chênh lệch giữa các tập và kết luận xếp hạng
1. **Khoảng cách khái quát hóa của Deep CNN (`-1.59 pp` Acc, `-2.53 pp` F1-macro):** Là hiện tượng bình thường khi chuyển từ tập validation nội bộ (`n=4,140`, tách theo track từ bộ train) sang Official Test độc lập lớn gấp 3 lần (`n=12,630`). Vì mỗi biển vật lý trong GTSRB Official Test gồm một chuỗi 30 khung hình tương quan, chỉ cần 1 track khó (ngược sáng, mờ, góc nghiêng) bị nhận diện nhầm (như 1 track lớp `27 Pedestrians` → `11` và 1 track lớp `17 No entry` → `12`) sẽ tạo ra 20–30 lỗi liên tiếp, làm giảm đáng kể recall ở lớp ít mẫu (`n=60`) và kéo F1-macro xuống mạnh hơn Accuracy.
2. **Độ ổn định của HOG + LinearSVC (`+0.83 pp` Acc, `+1.37 pp` F1-macro):** Đặc trưng hướng cạnh HOG bất biến với dịch chuyển độ sáng/màu sắc tổng thể và mô hình tuyến tính `C=0.1` có phương sai rất thấp, nên trên Official Test (có nhiều track rõ cạnh hơn một số track khó ở tập Robustness Clean) kết quả nhỉnh nhẹ so với Validation.
3. **Biến động của MobileNetV2 (`+4.31 pp` Acc):** Chênh lệch chủ yếu đến từ phân bố mẫu/track thuận lợi hơn một chút trên các lớp phổ biến có hình học đơn giản (`12, 13, 15, 17`), nhưng F1-macro vẫn chỉ đạt `47.41%`, khẳng định năng lực biểu diễn chưa đủ cho 43 lớp ở độ phân giải `64×64`.
4. **Kết luận nhất quán với Phase 8:**
   - **Deep CNN** là **mô hình tốt nhất** trên mọi tập đánh giá sạch và suy giảm tổng hợp (Validation `98.67%`, Robustness Clean `98.88%`, Robustness Mean-12 `77.23%`, Official Test `97.09%`), xứng đáng giữ vai trò **mô hình mặc định** của GTSRB43.
   - **HOG + LinearSVC** là **baseline mạnh, ổn định và vượt trội về tốc độ suy luận từng ảnh trên CPU** (`92.86%` Official Test, `1.35 ms` single-image median).
   - **MobileNetV2** tiếp tục được gắn nhãn nghiêm ngặt là **mô hình thử nghiệm** (`58.22%` Official Test, không dùng làm mặc định).

---

## 5. Đánh giá Latency & Throughput (CPU-only)

### Môi trường đo phần cứng & phần mềm
- **Hệ điều hành:** `Windows-11-10.0.26200-SP0`
- **CPU:** `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (`16` logical CPUs)
- **GPU TensorFlow:** **`[]` (CPU-only)**
- **RAM vật lý:** `15.71 GB` tổng (`~4.38 GB` khả dụng tại thời điểm đo)
- **Thư viện:** Python `3.12.10`, TensorFlow `2.22.0`, NumPy `2.5.5`, scikit-learn `1.10.0`, scikit-image `0.26.0`, Pillow `13.0.0`, joblib `1.6.0`
- **Quy ước đo thời gian:** Thời gian tải model (`model_load_seconds`) được đo **tách riêng** khỏi inference latency; bước warm-up nằm ngoài vòng lặp đo; batch evaluation ghi nhận rõ cả thời gian đọc đĩa + tiền xử lý (`preprocessing`) tách biệt với suy luận (`inference`).

### 5.1. Thời gian tải model & Batch Evaluation trên trọn bộ `12,630` ảnh Official Test

| Mô hình | Kích thước tệp | Tải model (`s`) | Batch size | Preprocessing + Disk I/O (`s` / `ms/img`) | Inference thuần (`s` / `ms/img`) | End-to-End (`s` / `ms/img`) | Throughput E2E (`img/s`) | Throughput Inference thuần (`img/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HOG + LinearSVC** | `0.61 MB` | **`0.003 s`** | `128` | `122.14 s` (`9.67 ms`)\* | **`0.17 s` (`0.013 ms`)** | `122.31 s` (`9.68 ms`)\* | `103.3 img/s`\* | **`75,056.2 img/s`** |
| **Deep CNN** | `11.00 MB` | `0.404 s` | `64` | `6.02 s` (`0.48 ms`) | `23.05 s` (`1.83 ms`) | **`29.07 s` (`2.30 ms`)** | **`434.5 img/s`** | `547.9 img/s` |
| **MobileNetV2 (Exp.)** | `23.77 MB` | `1.991 s` | `32` | `5.06 s` (`0.40 ms`) | `62.55 s` (`4.95 ms`) | `67.61 s` (`5.35 ms`) | `186.8 img/s` | `201.9 img/s` |

*\*Lưu ý minh bạch về Disk I/O cache ở Batch HOG-SVM:* HOG-SVM chạy đầu tiên trên 12.630 tệp `.ppm` chưa nằm trong OS filesystem cache (cold disk read + trích xuất HOG bằng `skimage` đơn luồng trên Python) nên `preprocessing` mất `122.14 s` (`9.67 ms/ảnh`). Khi Deep CNN và MobileNetV2 chạy liền sau đó, 12.630 ảnh đã nằm sẵn trong OS page cache và chỉ cần resize RGB nên `preprocessing` giảm còn `6.02 s` và `5.06 s`. Kết quả đo trên 150 ảnh sau warm-up dưới đây phản ánh chính xác tốc độ xử lý từng ảnh khi nóng cache.

### 5.2. Single-Image Inference sau Warm-up (`n = 150` ảnh, `warmup = 5`, `batch = 1`)

| Mô hình | Preprocess Median (`ms`) | Inference Median (`ms`) | End-to-End Median (`ms`) | End-to-End Mean (`ms`) | End-to-End P95 (`ms`) | Throughput E2E (`img/s`) |
|---|---:|---:|---:|---:|---:|---:|
| **HOG + LinearSVC** | `1.16 ms` | **`0.17 ms`** | **`1.35 ms`** | `1.53 ms` | **`2.33 ms`** | **`655.6 img/s`** |
| **Deep CNN** | `0.71 ms` | `825.72 ms` | `826.38 ms` | `841.10 ms` | `935.18 ms` | `1.19 img/s` |
| **MobileNetV2 (Exp.)** | `0.66 ms` | `213.51 ms` | `214.19 ms` | `219.97 ms` | `272.45 ms` | `4.55 img/s` |

**Nhận xét hiệu năng:**
- Ở chế độ **từng ảnh (tương tác Streamlit `batch=1`)**, **HOG + LinearSVC** nhanh hơn Deep CNN tới **~613×** (`1.35 ms` vs `826.38 ms` median). Deep CNN chịu overhead dispatch lớn của TensorFlow 2.22 eager/oneDNN trên CPU khi chạy `batch=1`, nhưng khi gom batch (`batch=64`) lại đạt **`434.5 img/s`** (`2.30 ms/ảnh`), nhanh hơn MobileNetV2 hơn **2.3×** (`186.8 img/s`).

---

## 6. Đánh giá hệ thống Streamlit (10 tiêu chí Mục 6)

Kiểm tra tự động bằng `tests/test_official_test_evaluation.py::test_streamlit_system_handover_checklist`, `tests/test_streamlit_gtsrb43.py` (11 tests) và `tests/test_traffic_law_mapping.py` (8 tests):

| # | Tiêu chí kiểm tra hệ thống Streamlit | Bằng chứng kiểm chứng thực tế | Trạng thái |
|---:|---|---|---|
| 1 | Legacy58 (`app.py`) hoạt động độc lập | SHA-256 `app.py`, `labels.csv`, `traffic_sign_model.keras`, `best_traffic_sign_model.keras` không đổi; `git diff -- app.py` trống; `test_legacy58_checkpoint_still_predicts_58_classes` PASS | PASS |
| 2 | GTSRB43 có đủ 3 lựa chọn mô hình | `MODEL_CHOICES` gồm `deep_cnn` (mặc định), `hog_svm`, `mobilenetv2` (gắn nhãn Thử nghiệm) | PASS |
| 3 | Upload ảnh và dự đoán | `decode_uploaded_image` kiểm tra định dạng/ảnh lỗi không làm biến đổi byte gốc; `predict_with_runtime` dự đoán thành công cả 3 mô hình cho nhãn trong `0..42` | PASS |
| 4 | Hiển thị nhãn, ý nghĩa tiếng Việt, hành động khuyến nghị | `format_sign_law_view` trả đủ `vietnamese_name`, `description_vi`, `driver_action_vi`, `prohibition_vi` cho cả 43 lớp | PASS |
| 5 | Hiển thị trạng thái tương đương pháp luật `direct / partial / unverified` | Xác minh trực tiếp trên `class 14` (`direct` — `P.122`), `class 10` (`partial` — `P.126` kèm điểm giống/khác/giới hạn), `class 30` (`unverified`) | PASS |
| 6 | Không tự suy ra mức phạt | Toàn bộ 43 lớp trong `vietnamese_labels.json` không chứa mức phạt tiền cố định (`0` khớp regex VND/đồng/triệu) và hiển thị cảnh báo phân biệt ý nghĩa – hành vi – xử phạt | PASS |
| 7 | Class 30 giữ `unverified` | `class_id=30` (`Beware of ice/snow`) có `vietnamese_sign_code=null`, `legal_documents=[]`, `source_urls=[]`, hiển thị đúng thông báo chuẩn không căn cứ giả | PASS |
| 8 | HOG-SVM không hiển thị confidence giả | `predict_with_runtime` trả `score_type="decision_score"`, `confidence=None`, `probabilities=None`; giao diện chỉ hiển thị điểm biên quyết định (decision score) | PASS |
| 9 | Mô phỏng Blur, Low Light, Noise không ghi đè ảnh gốc | `simulate_image_condition` trả ảnh `PIL.Image` mới trong bộ nhớ; kiểm tra byte-for-byte ảnh gốc trước và sau mô phỏng không đổi | PASS |
| 10 | Không trộn nhãn Legacy58 với GTSRB43 | `labels.csv` (58 lớp) tách biệt hoàn toàn với `data/gtsrb43/vietnamese_labels.json` (43 lớp) và `pages/1_GTSRB43_DT10.py` không đọc bất kỳ tệp mô hình/nhãn Legacy58 nào | PASS |

---

## 7. Các Caveat kế thừa và Giới hạn hệ thống (Công bố bắt buộc)

1. **Caveat Phase 5.1 (`RandomContrast` trong Deep CNN):** Checkpoint `deep_cnn_best.keras` và `deep_cnn_last.keras` được huấn luyện với layer `RandomContrast` giữ `value_range=(0, 255)` mặc định của Keras 3 trong khi ảnh đầu vào đã chuẩn hóa về `[0, 1]` (làm suy giảm cường độ augmentation tương phản lúc train). Khi suy luận (`training=False`), layer này là ánh xạ đồng nhất (không ảnh hưởng dự đoán) và kết quả Official Test vẫn đạt `97.09%`, nhưng đây là khiếm khuyết huấn luyện đã được lưu vết và giữ nguyên checkpoint theo nguyên tắc không retrain.
2. **Caveat Phase 6 (MobileNetV2 thử nghiệm):** MobileNetV2 chỉ đạt `53.91%` trên Validation, `34.58%` trung bình suy giảm Robustness và `58.22%` trên Official Test. Mô hình được giữ lại để đối chứng học thuật và gắn nhãn rõ **Thử nghiệm**, không dùng cho triển khai chính.
3. **Caveat Phase 8 (Ảnh mô phỏng tổng hợp ≠ ảnh thực tế ngoài đường):** Gaussian Blur, giảm sáng tuyến tính và nhiễu Gaussian trong Phase 8 & giao diện Streamlit chỉ là mô phỏng toán học trong bộ nhớ, không thay thế các điều kiện phức tạp ngoài đường thực tế như chuyển động nhòe phi tuyến (motion blur), ngược sáng chói đèn pha, mưa/sương mù, che khuất một phần hoặc biển báo bị nghiêng/phai màu.
4. **Caveat Phase 9 (Ánh xạ pháp luật Việt Nam & Luật `118/2025/QH15`):**
   - Toàn bộ nội dung ánh xạ biển báo và điều khoản trong `data/gtsrb43/vietnamese_labels.json` chỉ mang tính **tài liệu tham khảo học thuật**, **không phải tư vấn pháp lý** và **không phải công cụ kết luận vi phạm hay xử phạt**.
   - Chi tiết **Luật `118/2025/QH15`** (ban hành `10/12/2025`, hiệu lực `01/07/2026`, sửa đổi khoản 13 Điều 11 Luật `36/2024/QH15` chuyển thẩm quyền ban hành QCVN về báo hiệu đường bộ từ Bộ GTVT sang Bộ Xây dựng) được ghi nhận theo đúng mức độ đã xác minh tại ngày **`2026-12-19`**, với `QCVN 41:2024/BGTVT` (`51/2024/TT-BGTVT`, `docid=211908`) vẫn đang có hiệu lực chưa có quy chuẩn thay thế. Riêng 3 văn bản (`36/2024/QH15`, `118/2025/QH15`, `238/2026/NĐ-CP`) trỏ về cổng tra cứu chính thức `https://vanban.chinhphu.vn/` và `https://vbpl.vn/` kèm số hiệu chính xác (không tự bịa `docid`).
   - Có **6 lớp chỉ tương đương một phần** (`10, 16, 21, 27, 32, 42`) và **1 lớp không có biển tương đương** (`30` — Cảnh báo băng/tuyết).
5. **Khác biệt miền dữ liệu Đức (GTSRB) vs Việt Nam (`QCVN 41:2024/BGTVT`):** Mô hình được huấn luyện trên bộ ảnh biển báo Đức (biển nguy hiểm nền trắng, không viền xanh ở biển hết cấm), khác biệt trực quan với quy chuẩn Việt Nam (biển nguy hiểm nền vàng, biển `P.106a/b` có gạch chéo đỏ, `DP.*` viền xanh). Do đó không được suy luận rằng độ chính xác `97.09%` trên GTSRB Official Test sẽ tự động giữ nguyên trên ảnh đường phố Việt Nam.
6. **Baseline SHA-256 lịch sử:** Như đã ghi nhận từ Phase 7, hai tệp Legacy58 (`traffic_sign_model.keras`, `best_traffic_sign_model.keras`) và hai checkpoint Phase 6 chưa có bản ghi SHA-256 trong các báo cáo trước Phase 7, nhưng đã được khóa và chứng minh khớp tuyệt đối từ Phase 7 → Phase 8 → Phase 9 → Phase 10.

---

## 8. Kiểm thử, Bảo toàn SHA-256 và Git Audit (Mục 8)

### 8.1. Kiểm thử & Biên dịch
- **`py_compile` toàn dự án:** **34/34 tệp Python** (`app.py`, `pages/*.py`, `src/**/*.py`, `scripts/*.py`, `tests/*.py`) biên dịch sạch, `0` lỗi.
- **Toàn bộ test suite Phase 3–10 (`python -m unittest discover -s tests -p "test_*.py" -v`):** **46/46 PASS** (`0` failed, `0` skipped, `0` error, thời gian `31.556 s`):
  - `test_prepare_gtsrb.py` (Phase 3): 4/4 PASS
  - `test_hog_svm_pipeline.py` (Phase 4): 2/2 PASS
  - `test_deep_cnn_pipeline.py` (Phase 5): 6/6 PASS
  - `test_mobilenetv2_pipeline.py` (Phase 6): 6/6 PASS
  - `test_streamlit_gtsrb43.py` (Phase 7 + Legacy58 regression): 11/11 PASS
  - `test_robustness_evaluation.py` (Phase 8): 6/6 PASS
  - `test_traffic_law_mapping.py` (Phase 9): 8/8 PASS
  - `test_official_test_evaluation.py` (Phase 10): 3/3 PASS

### 8.2. Đối chiếu SHA-256 trước và sau Phase 10 (`14/14` khớp tuyệt đối)

| Tài sản lõi | SHA-256 (Trước & Sau Phase 10) | Trạng thái |
|---|---|---|
| `app.py` | `804f4e1d9a1badaf10e08da8357c58864ebca182af73d1ebe6e84e4b5eb75e0e` | MATCH |
| `traffic_sign_model.keras` | `629055fe10757aa97b689f139433c1aba77c3146d7287243fdb2bf7ab5089e28` | MATCH |
| `best_traffic_sign_model.keras` | `4cc69feba4b96b10776cb29062079eaa03ca09c908c5ff0a83dd090db8ded2c8` | MATCH |
| `labels.csv` | `b9ce4c747ab6db2f89f3700bbe7b4ea5991ebb88cf8ed55e6bc322828408eaaf` | MATCH |
| `models/gtsrb43/hog_svm/hog_svm_bundle.joblib` | `95fa1aa682e011af9c44a57c17be5a20bfc6cbeb41c600a899ae449cdb3ec22a` | MATCH |
| `models/gtsrb43/hog_svm/hog_svm_metadata.json` | `4c3e5ea0dccf2b1955615fdbce298f23eee6753f4cd1d130d48bc7f265dc1137` | MATCH |
| `models/gtsrb43/deep_cnn/deep_cnn_best.keras` | `a982acf75ec2b52559cfd7816ca5b52ef0449012843d4e971307f32f8b1c1db8` | MATCH |
| `models/gtsrb43/deep_cnn/deep_cnn_last.keras` | `a982acf75ec2b52559cfd7816ca5b52ef0449012843d4e971307f32f8b1c1db8` | MATCH |
| `models/gtsrb43/mobilenetv2/mobilenetv2_best.keras` | `92032817e99ce1e6e87e54a37e1f3462e8d38712770a423bac17685c56e49eb3` | MATCH |
| `models/gtsrb43/mobilenetv2/mobilenetv2_last.keras` | `d914b5e87363373928963c5b651c93268a6bce72511324f68d01e9018ecf53d0` | MATCH |
| `data/processed/gtsrb43_track_split_seed42_decontaminated.csv` | `d67b5745eeeab5fbd807faf59bafd033f2a456285295110da68bfd133778d761` | MATCH |
| `data/gtsrb43/vietnamese_labels.json` | `bac9d261dc256f7eb6e9906ad0d8459bf9979a182ca4aa007c729c5fcb6aa9d8` | MATCH |
| `data/raw/gtsrb/GT-final_test.csv` | `58a660fab5465cce66d7334eb9422ae09ed16186ad4500766b59b5a077a1c12f` | MATCH |
| `data/manifests/gtsrb_test_inventory.csv` | `71aee9dc23ee533e9d9843db32cbfda78c9cbc203afde6fb6540c9bde0441e99` | MATCH |

### 8.3. Git Diff & Danh sách tệp Phase 10
- `git diff --name-status`: Chỉ gồm `M README.md` (Phase 3) và `M requirements.txt` (Phase 4). `git diff -- app.py` trống. **Không commit, không push, không sửa dữ liệu gốc hay báo cáo Phase 3–9.**
- **Tệp mới tạo trong Phase 10:**
  - Code & kiểm thử: `src/gtsrb43/official_test_evaluation.py`, `scripts/evaluate_official_test.py`, `tests/test_official_test_evaluation.py`
  - Báo cáo bàn giao: `PHASE10_FINAL_EVALUATION_REPORT.md`, `FINAL_HANDOVER_CHECKLIST.md`
  - Artifacts kết quả (`reports/phase10_final/`, 13 tệp):
    - `FINAL_MODEL_COMPARISON.csv`
    - `FINAL_OFFICIAL_TEST_METRICS.json`
    - `FINAL_LATENCY_REPORT.json`
    - `FINAL_CLASSIFICATION_REPORT_hog_svm.csv`, `FINAL_CLASSIFICATION_REPORT_deep_cnn.csv`, `FINAL_CLASSIFICATION_REPORT_mobilenetv2.csv`
    - `FINAL_CONFUSION_MATRIX_hog_svm.csv`, `FINAL_CONFUSION_MATRIX_deep_cnn.csv`, `FINAL_CONFUSION_MATRIX_mobilenetv2.csv`
    - `FINAL_CONFUSION_MATRIX_hog_svm.png`, `FINAL_CONFUSION_MATRIX_deep_cnn.png`, `FINAL_CONFUSION_MATRIX_mobilenetv2.png`
    - `FINAL_CROSS_SPLIT_COMPARISON.png`

---

## 9. Hướng phát triển tiếp theo (Post-Handover Roadmap)

1. **Huấn luyện lại Deep CNN sạch caveat (phiên bản v2):** Sửa `RandomContrast(value_range=(0.0, 1.0))` đã chuẩn hóa trong `src/gtsrb43/deep_cnn.py` (không ghi đè checkpoint DT10 hiện tại) và bổ sung augmentation độ sáng/mờ nhẹ có kiểm soát để tăng sức bền với các track tối/mờ như lớp `17` và `27`.
2. **Tối ưu tốc độ suy luận từng ảnh trên CPU:** Xuất `deep_cnn_best.keras` sang `@tf.function` graph cố định, ONNX Runtime hoặc TFLite để giảm mạnh độ trễ `batch=1` (`826 ms` hiện tại) phục vụ thời gian thực trên Streamlit/edge.
3. **Mở rộng sang bộ dữ liệu biển báo thực tế Việt Nam (`QCVN 41:2024/BGTVT`):** Thu thập & gán nhãn dữ liệu thực địa đường phố Việt Nam (nền vàng, gạch chéo đỏ, biển phụ) kết hợp bước phát hiện vùng biển báo (object detection như YOLO/RT-DETR) trước khi phân loại.
4. **Cải thiện Transfer Learning trên GPU:** Fine-tune MobileNetV2 / ConvNeXt-Tiny / EfficientNetV2 ở độ phân giải đầu vào lớn hơn (`96×96` hoặc `128×128`) với lịch học warmup + cosine decay trên GPU để khai thác thực sự trọng số pretrained.
5. **Cập nhật định kỳ cơ sở dữ liệu pháp luật:** Theo dõi các thông tư/quy chuẩn mới do **Bộ Xây dựng** ban hành theo thẩm quyền của Luật `118/2025/QH15` và các sửa đổi mới của Nghị định xử phạt giao thông đường bộ.
