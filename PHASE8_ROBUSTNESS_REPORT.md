# PHASE 8 — ROBUSTNESS EVALUATION REPORT (DT10 — GTSRB43)

**Ngày hoàn tất:** `2026-12-19`  
**Thư mục dự án:** `d:\xamp\KTHP_Thang\traffic-sign-recognition-app`  
**Trạng thái:** **PASS WITH CAVEAT** *(đánh giá hoàn tất 39/39 tổ hợp mô hình × điều kiện, 35/35 test PASS, bảo toàn 11/11 SHA-256; kế thừa các caveat đã xác lập từ Phase 5.1, Phase 6 và giới hạn của ảnh mô phỏng tổng hợp).*

---

## 1. Mục tiêu và nguyên tắc khoa học

Phase 8 đánh giá độ bền (robustness) của cả ba mô hình thuộc namespace **GTSRB43** khi ảnh đầu vào bị suy giảm chất lượng trên cùng một tập ảnh độc lập:
1. **HOG + LinearSVC** (Phase 4)
2. **Deep CNN** (Phase 5)
3. **MobileNetV2 Transfer Learning** (Phase 6 — *mô hình thử nghiệm*)

Nguyên tắc bắt buộc đã tuân thủ tuyệt đối:
- **Chỉ đánh giá (evaluation-only):** Không train lại, không fine-tune, không đổi hyperparameters, không chọn checkpoint mới, không chỉnh sửa mô hình dựa trên kết quả robustness.
- **Cô lập dữ liệu:** Chỉ dùng split `robustness` (`3,840` ảnh). Không dùng `robustness` thay cho `validation`; **không sử dụng official test (`12,630` ảnh)**.
- **Không ghi đè ảnh gốc:** Toàn bộ ảnh suy giảm được tạo tức thời trong bộ nhớ với seed cố định, đảm bảo ba mô hình nhận cùng một bản ảnh biến đổi giống hệt nhau từng pixel.
- **Bảo toàn dự án:** Legacy58, Phase 4/5/6/7 artifacts và manifest decontaminated không bị sửa đổi; không commit/push Git.

---

## 2. Dataset, split sử dụng và kiểm tra leakage

- **Manifest bắt buộc:** `data/processed/gtsrb43_track_split_seed42_decontaminated.csv`
- **SHA-256 manifest:** `d67b5745eeeab5fbd807faf59bafd033f2a456285295110da68bfd133778d761`

| Hạng mục kiểm tra trước khi chạy | Kết quả thực tế | Trạng thái |
|---|---|---|
| Số ảnh theo split trong manifest | `train=31,221`, `validation=4,140`, `robustness=3,840` | PASS |
| Nguồn dữ liệu (`source`) trong manifest | `['train']` (`0` dòng official test) | PASS |
| Số ảnh đánh giá Phase 8 (chỉ `robustness`) | **`3,840` ảnh** | PASS |
| Độ phủ lớp (`class_id`) trên `robustness` | Đủ **43 lớp** (`0–42`), số ảnh/lớp từ `30` đến `210` | PASS |
| Số track vật lý trong `robustness` | `128` tracks | PASS |
| Trùng SHA-256 ảnh giữa `robustness` và `train`/`validation` | **`0`** | PASS |
| Rò rỉ track (`(class_id, track_id)`) giữa `robustness` và `train`/`validation` | **`0`** | PASS |
| Ảnh thiếu / không tồn tại trên đĩa | **`0`** | PASS |
| Tái lập kiểm chứng chéo với Phase 4 (`hog_svm_robustness_eval.json`) | Clean HOG-SVM khớp tới 12 chữ số (`acc=0.907291666667`, `f1_macro=0.863327653871`) | PASS |

---

## 3. Phương pháp tạo ảnh suy giảm và mức độ biến đổi

Toàn bộ biến đổi được áp dụng trên ảnh RGB gốc (trước bước resize/preprocessing riêng của từng mô hình) bằng `src/gtsrb43/robustness_evaluation.py` và trả về ảnh `PIL.Image` RGB mới `uint8 [0, 255]` trong bộ nhớ (seed gốc `base_seed = 42`, seed từng mẫu `base_seed + condition.seed_offset + sample_index`):

| Mã điều kiện | Nhóm | Mức độ | Tham số chính xác & cách xử lý pixel / thứ tự biến đổi |
|---|---|---|---|
| `clean` | Clean | Gốc | Ảnh RGB gốc không biến đổi (`copy()`). |
| `blur_mild` | Gaussian Blur | Nhẹ | Bộ lọc Gaussian 2D tách rời, `kernel_size = 3×3`, `sigma = 0.8`, đệm viền `reflect`, làm tròn & clip `[0, 255]` → `uint8`. |
| `blur_medium` | Gaussian Blur | Trung bình | Bộ lọc Gaussian 2D tách rời, `kernel_size = 5×5`, `sigma = 1.5`, đệm viền `reflect`, làm tròn & clip `[0, 255]` → `uint8`. |
| `blur_heavy` | Gaussian Blur | Nặng | Bộ lọc Gaussian 2D tách rời, `kernel_size = 7×7`, `sigma = 2.5`, đệm viền `reflect`, làm tròn & clip `[0, 255]` → `uint8`. |
| `low_light_mild` | Low Light | Nhẹ | Nhân tuyến tính `pixel_float32 × 0.70` (giảm 30% độ sáng), làm tròn & clip `[0, 255]` → `uint8`. |
| `low_light_medium` | Low Light | Trung bình | Nhân tuyến tính `pixel_float32 × 0.45` (giảm 55% độ sáng), làm tròn & clip `[0, 255]` → `uint8`. |
| `low_light_heavy` | Low Light | Nặng | Nhân tuyến tính `pixel_float32 × 0.25` (giảm 75% độ sáng), làm tròn & clip `[0, 255]` → `uint8`. |
| `noise_mild` | Gaussian Noise | Nhẹ | Cộng nhiễu Gaussian $\mathcal{N}(0, 10^2)$ trên thang `float32 [0, 255]`, làm tròn & clip `[0, 255]` → `uint8`. |
| `noise_medium` | Gaussian Noise | Trung bình | Cộng nhiễu Gaussian $\mathcal{N}(0, 25^2)$ trên thang `float32 [0, 255]`, làm tròn & clip `[0, 255]` → `uint8`. |
| `noise_heavy` | Gaussian Noise | Nặng | Cộng nhiễu Gaussian $\mathcal{N}(0, 45^2)$ trên thang `float32 [0, 255]`, làm tròn & clip `[0, 255]` → `uint8`. |
| `combo_blur_low_light` | Kết hợp | Kết hợp | **Bước 1:** Gaussian Blur (`k=5×5, σ=1.5`) → **Bước 2:** Low Light (`×0.45`). |
| `combo_low_light_noise` | Kết hợp | Kết hợp | **Bước 1:** Low Light (`×0.45`) → **Bước 2:** Gaussian Noise (`σ=25.0`, clip `[0, 255]`). |
| `combo_blur_noise` | Kết hợp | Kết hợp | **Bước 1:** Gaussian Blur (`k=5×5, σ=1.5`) → **Bước 2:** Gaussian Noise (`σ=25.0`, clip `[0, 255]`). |

---

## 4. Preprocessing riêng cho từng mô hình

Mỗi mô hình sử dụng chính xác hợp đồng tiền xử lý đã được kiểm chứng ở Phase 4–7; **tắt hoàn toàn augmentation huấn luyện (`training=False`)**:

1. **HOG + LinearSVC (`models/gtsrb43/hog_svm/hog_svm_bundle.joblib`):**
   - Chuyển ảnh sang grayscale (`L`), resize bilinear `64×64`, `float32`, trích HOG đúng cấu hình lưu trong bundle (`orientations=9`, `pixels_per_cell=(8,8)`, `cells_per_block=(2,2)`, `block_norm="L2-Hys"`, `transform_sqrt=True` → `1,764` đặc trưng).
   - Dự đoán bằng `decision_function` (chỉ xếp hạng theo `decision_score`; **không hiển thị xác suất/confidence giả**).
2. **Deep CNN (`models/gtsrb43/deep_cnn/deep_cnn_best.keras`):**
   - Ảnh RGB, resize bilinear `64×64`, chuẩn hóa `float32 / 255.0` về `[0, 1]`.
   - Suy luận `model(batch_x, training=False)` (`batch_size=64`), xuất 43 xác suất softmax (sai số tổng hàng tối đa `< 1e-3`, thực tế `~1e-6`).
3. **MobileNetV2 (`models/gtsrb43/mobilenetv2/mobilenetv2_best.keras`):**
   - Ảnh RGB, resize bilinear `64×64`, chuẩn hóa `float32 / 255.0` về `[0, 1]`.
   - Layer nội tại `mobilenetv2_preprocess` nhân `255.0` rồi gọi `mobilenet_v2.preprocess_input` đúng một lần để ánh xạ sang `[-1, 1]`. Suy luận `model(batch_x, training=False)` (`batch_size=32`), xuất 43 xác suất softmax.

---

## 5. Kết quả thực nghiệm trên tập Robustness (`n = 3,840`)

### 5.1. Bảng tổng hợp ba mô hình theo từng điều kiện

| Điều kiện | HOG-SVM Acc (Δ / Rel%) | HOG-SVM F1-macro (Δ / Rel%) | Deep CNN Acc (Δ / Rel%) | Deep CNN F1-macro (Δ / Rel%) | MobileNetV2 (Exp.) Acc (Δ / Rel%) | MobileNetV2 (Exp.) F1-macro (Δ / Rel%) |
|---|---:|---:|---:|---:|---:|---:|
| **Clean (Original)** | `0.9073` (`0.0000` / `0.0%`) | `0.8633` (`0.0000` / `0.0%`) | **`0.9888`** (`0.0000` / `0.0%`) | **`0.9832`** (`0.0000` / `0.0%`) | `0.5471` (`0.0000` / `0.0%`) | `0.4401` (`0.0000` / `0.0%`) |
| Blur — Mild (`k=3, σ=0.8`) | `0.8635` (`-0.0438` / `-4.8%`) | `0.8131` (`-0.0503` / `-5.8%`) | **`0.9667`** (`-0.0221` / `-2.2%`) | **`0.9571`** (`-0.0262` / `-2.7%`) | `0.5326` (`-0.0146` / `-2.7%`) | `0.4289` (`-0.0112` / `-2.5%`) |
| Blur — Medium (`k=5, σ=1.5`) | `0.7594` (`-0.1479` / `-16.3%`) | `0.7013` (`-0.1620` / `-18.8%`) | **`0.8604`** (`-0.1284` / `-13.0%`) | **`0.8500`** (`-0.1333` / `-13.6%`) | `0.4435` (`-0.1036` / `-18.9%`) | `0.3459` (`-0.0942` / `-21.4%`) |
| Blur — Heavy (`k=7, σ=2.5`) | `0.6013` (`-0.3060` / `-33.7%`) | `0.5213` (`-0.3420` / `-39.6%`) | **`0.6609`** (`-0.3279` / `-33.2%`) | **`0.6441`** (`-0.3391` / `-34.5%`) | `0.3214` (`-0.2258` / `-41.3%`) | `0.2367` (`-0.2034` / `-46.2%`) |
| Low Light — Mild (`×0.70`) | `0.9021` (`-0.0052` / `-0.6%`) | `0.8593` (`-0.0040` / `-0.5%`) | **`0.9844`** (`-0.0044` / `-0.4%`) | **`0.9803`** (`-0.0029` / `-0.3%`) | `0.5289` (`-0.0182` / `-3.3%`) | `0.4339` (`-0.0062` / `-1.4%`) |
| Low Light — Medium (`×0.45`) | `0.8940` (`-0.0133` / `-1.5%`) | `0.8526` (`-0.0107` / `-1.2%`) | **`0.9734`** (`-0.0154` / `-1.6%`) | **`0.9744`** (`-0.0088` / `-0.9%`) | `0.4979` (`-0.0492` / `-9.0%`) | `0.3819` (`-0.0582` / `-13.2%`) |
| Low Light — Heavy (`×0.25`) | `0.8635` (`-0.0438` / **`-4.8%`**) | `0.8237` (`-0.0397` / `-4.6%`) | **`0.9292`** (`-0.0596` / `-6.0%`) | **`0.9432`** (`-0.0401` / **`-4.1%`**) | `0.4188` (`-0.1284` / `-23.5%`) | `0.2862` (`-0.1539` / `-35.0%`) |
| Noise — Mild (`σ=10`) | `0.7214` (`-0.1859` / `-20.5%`) | `0.6754` (`-0.1879` / `-21.8%`) | **`0.9047`** (`-0.0841` / `-8.5%`) | **`0.8850`** (`-0.0982` / `-10.0%`) | `0.3909` (`-0.1563` / `-28.6%`) | `0.3085` (`-0.1316` / `-29.9%`) |
| Noise — Medium (`σ=25`) | `0.5375` (`-0.3698` / `-40.8%`) | `0.4883` (`-0.3750` / `-43.4%`) | **`0.6953`** (`-0.2935` / `-29.7%`) | **`0.6724`** (`-0.3109` / `-31.6%`) | `0.2440` (`-0.3031` / `-55.4%`) | `0.1575` (`-0.2826` / `-64.2%`) |
| Noise — Heavy (`σ=45`) | `0.3753` (`-0.5320` / `-58.6%`) | `0.3111` (`-0.5522` / `-64.0%`) | **`0.4990`** (`-0.4898` / `-49.5%`) | **`0.4935`** (`-0.4897` / `-49.8%`) | `0.1477` (`-0.3995` / `-73.0%`) | `0.0777` (`-0.3624` / `-82.4%`) |
| Blur + Low Light | `0.7359` (`-0.1714` / `-18.9%`) | `0.6760` (`-0.1874` / `-21.7%`) | **`0.8008`** (`-0.1880` / `-19.0%`) | **`0.7905`** (`-0.1927` / `-19.6%`) | `0.3417` (`-0.2055` / `-37.6%`) | `0.2701` (`-0.1700` / `-38.6%`) |
| Low Light + Noise | `0.3003` (`-0.6070` / `-66.9%`) | `0.2428` (`-0.6206` / `-71.9%`) | **`0.4193`** (`-0.5695` / `-57.6%`) | **`0.4224`** (`-0.5608` / `-57.0%`) | `0.1349` (`-0.4122` / `-75.3%`) | `0.0734` (`-0.3667` / `-83.3%`) |
| Blur + Noise | `0.3651` (`-0.5422` / `-59.8%`) | `0.3183` (`-0.5450` / `-63.1%`) | **`0.5737`** (`-0.4151` / `-42.0%`) | **`0.5653`** (`-0.4180` / `-42.5%`) | `0.1471` (`-0.4000` / `-73.1%`) | `0.0863` (`-0.3538` / `-80.4%`) |
| **Trung bình 12 điều kiện suy giảm** | `0.6599` | `0.6069` | **`0.7723`** | **`0.7648`** | `0.3458` | `0.2573` |

### 5.2. Số ảnh đúng / sai và Precision-macro / Recall-macro / F1-weighted (các mốc trọng yếu)

| Mô hình | Điều kiện | Đúng / Tổng | Sai | Precision-macro | Recall-macro | F1-weighted |
|---|---|---:|---:|---:|---:|---:|
| HOG + LinearSVC | Clean | `3,484 / 3,840` | `356` | `0.8769` | `0.8724` | `0.9017` |
| HOG + LinearSVC | Blur Heavy | `2,309 / 3,840` | `1,531` | `0.5497` | `0.5575` | `0.5883` |
| HOG + LinearSVC | Low Light Heavy | `3,316 / 3,840` | `524` | `0.8482` | `0.8389` | `0.8554` |
| HOG + LinearSVC | Noise Heavy | `1,441 / 3,840` | `2,399` | `0.5074` | `0.3429` | `0.3405` |
| HOG + LinearSVC | Low Light + Noise | `1,153 / 3,840` | `2,687` | `0.4134` | `0.2604` | `0.2702` |
| Deep CNN | Clean | `3,797 / 3,840` | `43` | `0.9841` | `0.9843` | `0.9887` |
| Deep CNN | Blur Heavy | `2,538 / 3,840` | `1,302` | `0.8001` | `0.6473` | `0.6882` |
| Deep CNN | Low Light Heavy | `3,568 / 3,840` | `272` | `0.9555` | `0.9444` | `0.9349` |
| Deep CNN | Noise Heavy | `1,916 / 3,840` | `1,924` | `0.6611` | `0.4945` | `0.5435` |
| Deep CNN | Low Light + Noise | `1,610 / 3,840` | `2,230` | `0.6317` | `0.4095` | `0.4677` |
| MobileNetV2 (Exp.) | Clean | `2,101 / 3,840` | `1,739` | `0.4537` | `0.4469` | `0.5409` |
| MobileNetV2 (Exp.) | Blur Heavy | `1,234 / 3,840` | `2,606` | `0.2541` | `0.2427` | `0.3123` |
| MobileNetV2 (Exp.) | Low Light Heavy | `1,608 / 3,840` | `2,232` | `0.3027` | `0.2945` | `0.4044` |
| MobileNetV2 (Exp.) | Noise Heavy | `567 / 3,840` | `3,273` | `0.1324` | `0.0918` | `0.1090` |
| MobileNetV2 (Exp.) | Low Light + Noise | `518 / 3,840` | `3,322` | `0.1431` | `0.0850` | `0.1041` |

*Toàn bộ 39 dòng chi tiết lưu trong `reports/phase8_robustness/robustness_summary_comparison.csv` và 39 báo cáo 43 lớp trong `reports/phase8_robustness/classification_reports/`.*

---

## 6. Biểu đồ và phân tích Confusion Matrix

Các biểu đồ được sinh tự động từ kết quả thực nghiệm (đã kiểm tra trực quan):
- Accuracy theo mức độ suy giảm (Blur / Low Light / Noise): `reports/phase8_robustness/charts/robustness_accuracy_by_severity.png`
- F1-macro theo mức độ suy giảm (Blur / Low Light / Noise): `reports/phase8_robustness/charts/robustness_f1_macro_by_severity.png`
- Mức suy giảm tuyệt đối so với Clean (Accuracy drop & F1-macro drop trên 12 điều kiện): `reports/phase8_robustness/charts/robustness_drop_vs_clean.png`
- Heatmap tổng quan 3 mô hình × 13 điều kiện (Accuracy & F1-macro): `reports/phase8_robustness/charts/robustness_overview_heatmap.png`
- Heatmap Recall 43 lớp × 13 điều kiện cho cả 3 mô hình: `reports/phase8_robustness/charts/robustness_per_class_recall_heatmap.png`
- Confusion matrices 43×43: đủ `39` tệp CSV và `21` biểu đồ PNG cho 7 điều kiện trọng yếu (`clean`, `blur_heavy`, `low_light_heavy`, `noise_heavy`, `combo_blur_low_light`, `combo_low_light_noise`, `combo_blur_noise`) tại `reports/phase8_robustness/confusion_matrices/`.

**Quan sát nổi bật từ Confusion Matrices & Heatmap:**
1. **Dưới `Low Light + Noise` (điều kiện khó nhất):** Do giảm sáng `×0.45` nén biên độ tín hiệu trước khi cộng nhiễu `σ=25`, tỷ lệ tín hiệu trên nhiễu (SNR) giảm mạnh. Trên confusion matrix của **Deep CNN** (`deep_cnn_combo_low_light_noise_confusion_matrix.png`), xuất hiện rõ xu hướng **sụp đổ dự đoán dồn về cột Class 14 (Stop)** và một phần sang **Class 25 (Road work)** đối với nhiều nhóm biển tốc độ và cấm khác nhau.
2. **Dưới `Gaussian Noise`:** **HOG + LinearSVC** giảm sâu ngay từ mức nhẹ `σ=10` (`-18.59%` Acc) vì đạo hàm không gian bậc nhất trong HOG khuếch đại trực tiếp nhiễu pixel cao tần.
3. **Dưới `Low Light`:** Cả **HOG + LinearSVC** và **Deep CNN** đều rất bền trước suy giảm độ sáng tuyến tính (`Low Light Heavy ×0.25`: HOG chỉ giảm `-4.38%` Acc / `-4.82%` tương đối nhờ chuẩn hóa khối `L2-Hys` bất biến tỉ lệ cường độ sáng; Deep CNN giảm `-5.96%` Acc / `-4.07%` F1-macro tương đối nhờ BatchNorm + đặc trưng hình dạng/màu).
4. **Dưới `Gaussian Blur Heavy (k=7, σ=2.5)`:** Toàn bộ mô hình giảm mạnh (`-30.6%` đến `-32.8%` Acc ở HOG/CNN) do ảnh gốc GTSRB vốn có kích thước nhỏ (nhiều mẫu chỉ `25–50 px`), làm mờ mạnh xóa mất chữ số tốc độ và chi tiết mảnh bên trong biển.

---

## 7. Phân tích từng lớp (Per-class robustness — đủ cả 43 lớp)

Trung bình trên 12 điều kiện suy giảm (`reports/phase8_robustness/robustness_per_class.csv`, không loại bỏ lớp yếu):

### 7.1. HOG + LinearSVC (Phase 4)
- **Top 5 lớp bị ảnh hưởng nặng nhất (theo `mean_f1_drop`):**
  1. Class `15` (*No vehicles*, support `60`): Clean F1 `0.9836` → Mean degraded F1 `0.4810` (`-0.5026`, mean recall `0.5958`)
  2. Class `6` (*End of speed limit 80 km/h*, support `30`): `0.9836` → `0.5175` (`-0.4661`, mean recall `0.5556`)
  3. Class `20` (*Dangerous curve to the right*, support `30`): `0.6792` → `0.2169` (`-0.4624`, mean recall `0.1583`)
  4. Class `3` (*Speed limit 60 km/h*, support `150`): `0.8916` → `0.4411` (`-0.4505`, mean recall `0.4806`)
  5. Class `8` (*Speed limit 120 km/h*, support `150`): `0.8310` → `0.3958` (`-0.4352`, mean recall `0.3294`)
- **Top 5 lớp giữ nhận diện tốt nhất (theo `mean_deg_f1`):**
  1. Class `0` (*Speed limit 20 km/h*, support `30`): Clean `0.9836` → Mean `0.9651` (`-0.0185`)
  2. Class `9` (*No passing*, support `150`): Clean `0.9835` → Mean `0.9144` (`-0.0691`)
  3. Class `17` (*No entry*, support `120`): Clean `1.0000` → Mean `0.8253` (`-0.1747`)
  4. Class `16` (*Vehicles over 3.5t prohibited*, support `30`): Clean `1.0000` → Mean `0.8174` (`-0.1826`)
  5. Class `33` (*Turn right ahead*, support `60`): Clean `0.9916` → Mean `0.8151` (`-0.1765`)

### 7.2. Deep CNN (Phase 5)
- **Top 5 lớp bị ảnh hưởng nặng nhất (theo `mean_f1_drop`):**
  1. Class `42` (*End of no passing >3.5t*, support `30`): Clean F1 `1.0000` → Mean degraded F1 `0.4743` (`-0.5257`, mean recall `0.4417`)
  2. Class `20` (*Dangerous curve to the right*, support `30`): `1.0000` → `0.5004` (`-0.4996`, mean recall `0.5361`)
  3. Class `15` (*No vehicles*, support `60`): `1.0000` → `0.5099` (`-0.4901`, mean recall `0.6333`)
  4. Class `6` (*End of speed limit 80 km/h*, support `30`): `1.0000` → `0.5297` (`-0.4703`, mean recall `0.4972`)
  5. Class `41` (*End of no passing*, support `30`): `0.7407` → `0.2913` (`-0.4494`, mean recall `0.2750`)
- **Top 5 lớp giữ nhận diện tốt nhất (theo `mean_deg_f1`):**
  1. Class `16` (*Vehicles over 3.5t prohibited*, support `30`): Clean `1.0000` → Mean `0.9972` (`-0.0028`, mean recall `0.9972`)
  2. Class `37` (*Go straight or left*, support `30`): Clean `1.0000` → Mean `0.9668` (`-0.0332`)
  3. Class `9` (*No passing*, support `150`): Clean `0.9740` → Mean `0.9608` (`-0.0132`)
  4. Class `12` (*Priority road*, support `210`): Clean `0.9904` → Mean `0.9552` (`-0.0351`)
  5. Class `39` (*Keep left*, support `30`): Clean `1.0000` → Mean `0.9538` (`-0.0462`)

### 7.3. MobileNetV2 (Phase 6 — Experimental)
- **Top 5 lớp bị ảnh hưởng nặng nhất (theo `mean_f1_drop`):**
  1. Class `32` (*End of all speed and passing limits*, support `30`): `0.6154` → `0.0851` (`-0.5303`)
  2. Class `15` (*No vehicles*, support `60`): `0.9748` → `0.5128` (`-0.4620`)
  3. Class `19` (*Dangerous curve to the left*, support `30`): `0.5538` → `0.1658` (`-0.3881`)
  4. Class `7` (*Speed limit 100 km/h*, support `150`): `0.6279` → `0.2765` (`-0.3514`)
  5. Class `13` (*Yield*, support `210`): `0.9412` → `0.5909` (`-0.3503`)
- **Top 5 lớp giữ nhận diện tốt nhất (theo `mean_deg_f1`):**
  1. Class `14` (*Stop*, support `60`): `1.0000` → `0.7840` (`-0.2160`)
  2. Class `12` (*Priority road*, support `210`): `0.9327` → `0.7533` (`-0.1794`)
  3. Class `17` (*No entry*, support `120`): `0.9536` → `0.6100` (`-0.3436`)
  4. Class `13` (*Yield*, support `210`): `0.9412` → `0.5909` (`-0.3503`)
  5. Class `15` (*No vehicles*, support `60`): `0.9748` → `0.5128` (`-0.4620`)

**Nhận xét chung theo lớp:** Các biển **hết hạn chế có nét mảnh màu xám/trắng** (Class `6`, `32`, `41`, `42`) và **biển cấm rỗng/nét mảnh** (Class `15`, `20`) đặc biệt dễ suy giảm dưới nhiễu và làm mờ trên cả 3 mô hình; trong khi các biển có hình khối hoặc mảng màu độ tương phản mạnh (Class `9`, `12`, `14`, `16`, `17`) giữ độ nhận diện tốt hơn rõ rệt.

---

## 8. Đánh giá thời gian xử lý và Latency

- **Phần cứng & môi trường:** Windows 11 (`Windows-11-10.0.26200-SP0`), CPU `Intel64 Family 6 Model 154 Stepping 3` (`16` logical cores), TensorFlow `2.22.0` **CPU-only** (`GPUs: []`), RAM tổng `15.71 GiB` (`16.87 GB`), Python `3.12.10`, NumPy `2.5.5`, scikit-learn `1.10.0`, scikit-image `0.26.0`, Pillow `13.0.0`.
- **Giao thức đo đồng nhất:** Không tính thời gian tải model và không tính thời gian tạo ảnh biến đổi; làm nóng (`warm-up`) trước khi bấm giờ; đo cùng điều kiện CPU cho cả 3 mô hình.

### 8.1. Batch Inference (toàn bộ `n = 3,840` ảnh Clean robustness)

| Mô hình | Batch size | Preprocess tổng (s) | Inference tổng (s) | End-to-End tổng (s) | Preprocess (ms/ảnh) | Inference (ms/ảnh) | End-to-End (ms/ảnh) | Throughput Inference (ảnh/s) | Throughput End-to-End (ảnh/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HOG + LinearSVC** | 128 | `2.7190` | `0.0924` | **`2.8114`** | `0.708` | `0.024` | **`0.732`** | **`41,558.6`** | **`1,365.9`** |
| **Deep CNN** | 64 | `0.2589` | `4.9510` | `5.2099` | `0.067` | `1.289` | `1.357` | `775.6` | `737.1` |
| **MobileNetV2 (Exp.)** | 32 | `0.2640` | `11.9593` | `12.2233` | `0.069` | `3.114` | `3.183` | `321.1` | `314.2` |

### 8.2. Single-Image Inference sau warm-up (`n = 150`, `batch = 1`, `5` warm-up runs)

| Mô hình | Preprocess median (ms) | Inference median (ms) | End-to-End median (ms) | End-to-End mean (ms) | End-to-End p95 (ms) | Throughput End-to-End (ảnh/s) |
|---|---:|---:|---:|---:|---:|---:|
| **HOG + LinearSVC** | `5.27` | **`0.18`** | **`5.44`** | `6.06` | `10.53` | **`165.13`** |
| **Deep CNN** | `0.50` | `560.18` | `560.71` | `562.67` | `590.45` | `1.78` |
| **MobileNetV2 (Exp.)** | `0.51` | `133.43` | `133.93` | `137.54` | `152.50` | `7.27` |

*Ghi chú latency:* Với ảnh đơn trên CPU, **HOG + LinearSVC** nhanh vượt trội (**~5.44 ms** end-to-end, nhanh gấp **~24.6×** so với MobileNetV2 và **~103×** so với Deep CNN eager call). Deep CNN tuy nhanh hơn MobileNetV2 ở chế độ batch 64 (`1.36 ms/ảnh` vs `3.18 ms/ảnh`), nhưng ở chế độ eager `batch=1` chịu overhead dispatch lớn trên TensorFlow 2.22 CPU (`~560.7 ms/ảnh`).

---

## 9. Hạn chế của phép mô phỏng & các Caveat kế thừa

### 9.1. Hạn chế của mô phỏng Phase 8
- **Ảnh mô phỏng ≠ ảnh thực tế ngoài đường:** Phép Gaussian Blur đẳng hướng, giảm sáng tuyến tính đồng đều và nhiễu Gaussian cộng tính không tái hiện đầy đủ hiện tượng thực tế như motion blur có hướng, chói đèn pha cục bộ, bóng đổ che khuất một phần, mưa/sương mù, sai màu cảm biến, góc chụp nghiêng mạnh hoặc biển báo bị rách/bạc màu.
- **Kích thước ảnh nhỏ của GTSRB:** Nhiều ảnh gốc trong GTSRB chỉ `25–50 px`, nên blur kernel `7×7` tạo hiệu ứng suy giảm mạnh hơn nhiều so với ảnh độ phân giải cao.
- **Không đại diện cho official test:** Kết quả Phase 8 chỉ phản ánh split `robustness` (`3,840` ảnh, `128` track); không dùng để thay thế `validation` hay `official test` (`12,630` ảnh).
- **Chưa bao gồm phép xoay (rotation) hoặc motion blur có hướng** trong lượt đánh giá lõi này (tập trung đúng các nhóm yêu cầu Blur / Low Light / Noise và 3 tổ hợp kết hợp).

### 9.2. Các Caveat kế thừa từ Phase 5.1 & Phase 6
- **Phase 5.1 Caveat (Deep CNN):** Hai checkpoint `deep_cnn_best.keras` và `deep_cnn_last.keras` giữ `RandomContrast.value_range=(0, 255)` lúc huấn luyện trên dữ liệu `[0, 1]`. Trong toàn bộ Phase 8, suy luận chạy với `training=False` (augmentation không hoạt động), tuy nhiên caveat huấn luyện này vẫn được giữ nguyên khi diễn giải kết quả.
- **Phase 6 Caveat (MobileNetV2):** Mô hình MobileNetV2 Transfer Learning có độ chính xác gốc thấp (`53.91%` validation / `54.71%` clean robustness) và tiếp tục được ghi nhận là **mô hình thử nghiệm**, không dùng để thay thế các baseline mạnh hơn.

---

## 10. Kết luận: Mô hình nào bền hơn trong từng điều kiện?

Không có một mô hình nào tối ưu tuyệt đối ở mọi tiêu chí:
1. **Về độ chính xác tuyệt đối (Accuracy & F1-macro) trên tất cả 13 điều kiện:** **Deep CNN (Phase 5)** đứng đầu trên cả Clean (`98.88%` / `98.32%`) lẫn toàn bộ 12 điều kiện suy giảm (trung bình `77.23%` Acc / `76.48%` F1-macro), đặc biệt vượt trội rõ rệt so với HOG-SVM trong điều kiện có nhiễu (`Noise Mild`: `90.47%` vs `72.14%`; `Blur + Noise`: `57.37%` vs `36.51%`). Tuy vậy, dưới nhiễu rất nặng (`Noise Heavy` `49.90%`, `Low Light + Noise` `41.93%`), Deep CNN vẫn suy giảm nghiêm trọng và chưa đủ tin cậy cho vận hành thực tế nếu không có tiền xử lý/huấn luyện tăng cường phù hợp.
2. **Về tỷ lệ duy trì tương đối dưới thiếu sáng thuần (`Low Light Heavy ×0.25`) và tốc độ suy luận CPU:** **HOG + LinearSVC (Phase 4)** có mức sụt giảm Accuracy tương đối nhỏ nhất dưới `Low Light Heavy` (`-4.82%` tương đối, `90.73% → 86.35%` so với `-6.03%` của Deep CNN) nhờ tính bất biến tỉ lệ độ sáng của chuẩn hóa khối HOG, đồng thời đạt tốc độ suy luận CPU nhanh nhất ở cả batch (`1,365.9 img/s`) và single-image (`5.44 ms` median). Tuy nhiên HOG-SVM rất nhạy với nhiễu Gaussian (`-20.5%` đến `-66.9%` tương đối).
3. **MobileNetV2 (Phase 6 — Experimental):** Có nền Clean thấp (`54.71%` Acc / `44.01%` F1-macro) và sụt giảm tương đối mạnh nhất ở hầu hết các điều kiện suy giảm (đặc biệt `Low Light + Noise`: `13.49%` Acc / `7.34%` F1-macro, `-83.3%` tương đối); tiếp tục giữ vai trò mô hình thử nghiệm đối chứng.

---

## 11. Kiểm thử, Artifacts, SHA-256 Audit & Trạng thái Git

### 11.1. File mới tạo và Artifacts Phase 8
- Mã nguồn & test:
  - `src/gtsrb43/robustness_evaluation.py`
  - `scripts/evaluate_robustness.py`
  - `tests/test_robustness_evaluation.py`
  - `PHASE8_ROBUSTNESS_REPORT.md`
- Thư mục kết quả riêng `reports/phase8_robustness/` (không ghi đè Phase 4–7):
  - `robustness_metrics.json`, `robustness_summary_comparison.csv`, `robustness_per_class.csv`, `robustness_latency.json`, `robustness_latency_summary.csv`
  - `classification_reports/` (`39` tệp CSV 43 lớp)
  - `confusion_matrices/` (`39` tệp CSV 43×43 + `21` biểu đồ PNG cho 7 điều kiện trọng yếu × 3 mô hình)
  - `charts/` (`5` biểu đồ tổng hợp PNG)

### 11.2. Kết quả kiểm thử
- **`py_compile`:** Toàn bộ `29/29` tệp Python trong dự án (bao gồm 3 tệp mới Phase 8) biên dịch thành công (`EXIT=0`).
- **Full test & regression suite (`python -m unittest discover -s tests -p "test_*.py" -v`):**
  - **35 / 35 PASS** (`0` Failed, `0` Skipped, `0` Error, `10.602s`): Phase 3 (`4`), Phase 4 (`2`), Phase 5 (`6`), Phase 6 (`6`), Phase 7 + Legacy58 (`11`), Phase 8 (`6`).

### 11.3. Xác minh SHA-256 sau Phase 8 (11 / 11 KHÔNG ĐỔI)
- `app.py`: `804f4e1d9a1badaf10e08da8357c58864ebca182af73d1ebe6e84e4b5eb75e0e` — **KHÔNG ĐỔI**
- `traffic_sign_model.keras`: `629055fe10757aa97b689f139433c1aba77c3146d7287243fdb2bf7ab5089e28` — **KHÔNG ĐỔI**
- `best_traffic_sign_model.keras`: `4cc69feba4b96b10776cb29062079eaa03ca09c908c5ff0a83dd090db8ded2c8` — **KHÔNG ĐỔI**
- `labels.csv`: `b9ce4c747ab6db2f89f3700bbe7b4ea5991ebb88cf8ed55e6bc322828408eaaf` — **KHÔNG ĐỔI**
- `models/gtsrb43/hog_svm/hog_svm_bundle.joblib`: `95fa1aa682e011af9c44a57c17be5a20bfc6cbeb41c600a899ae449cdb3ec22a` — **KHÔNG ĐỔI**
- `models/gtsrb43/hog_svm/hog_svm_metadata.json`: `4c3e5ea0dccf2b1955615fdbce298f23eee6753f4cd1d130d48bc7f265dc1137` — **KHÔNG ĐỔI**
- `models/gtsrb43/deep_cnn/deep_cnn_best.keras`: `a982acf75ec2b52559cfd7816ca5b52ef0449012843d4e971307f32f8b1c1db8` — **KHÔNG ĐỔI**
- `models/gtsrb43/deep_cnn/deep_cnn_last.keras`: `a982acf75ec2b52559cfd7816ca5b52ef0449012843d4e971307f32f8b1c1db8` — **KHÔNG ĐỔI**
- `models/gtsrb43/mobilenetv2/mobilenetv2_best.keras`: `92032817e99ce1e6e87e54a37e1f3462e8d38712770a423bac17685c56e49eb3` — **KHÔNG ĐỔI**
- `models/gtsrb43/mobilenetv2/mobilenetv2_last.keras`: `d914b5e87363373928963c5b651c93268a6bce72511324f68d01e9018ecf53d0` — **KHÔNG ĐỔI**
- `data/processed/gtsrb43_track_split_seed42_decontaminated.csv`: `d67b5745eeeab5fbd807faf59bafd033f2a456285295110da68bfd133778d761` — **KHÔNG ĐỔI**

### 11.4. Kiểm tra điều kiện dừng
- Official test (`12,630` ảnh): **Chưa được sử dụng**.
- Huấn luyện / fine-tuning: **Không thực hiện**.
- Git: **Không `git add .`, không commit, không push**.
- **Điểm dừng:** Chờ người dùng xác nhận trước khi chuyển sang **Phase 9**.
