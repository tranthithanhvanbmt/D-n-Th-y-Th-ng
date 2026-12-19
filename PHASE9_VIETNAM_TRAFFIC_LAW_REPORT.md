# PHASE 9 — MAPPING BIỂN BÁO VÀ TRA CỨU LUẬT GIAO THÔNG VIỆT NAM (DT10 — GTSRB43)

**Ngày kiểm tra hiệu lực văn bản pháp luật:** `2026-12-19`  
**Thư mục dự án:** `d:\xamp\KTHP_Thang\traffic-sign-recognition-app`  
**Trạng thái:** **PASS WITH CAVEAT** *(hoàn tất ánh xạ kiểm chứng đủ 43/43 lớp GTSRB43, cập nhật hiển thị Streamlit an toàn, 43/43 test PASS, 31/31 compile PASS, 11/11 SHA-256 bảo toàn; ghi nhận rõ 6 lớp chỉ tương đương một phần, 1 lớp chưa có biển tương đương tại Việt Nam và 3 URL cổng văn bản Chính phủ trỏ về trang tra cứu gốc do không tự bịa `docid`).*

---

## 1. Bảng tổng hợp phân loại ánh xạ 43 lớp GTSRB43

| Nhóm | Số lớp | Danh sách `class_id` |
|---|---:|---|
| Tương đương trực tiếp (`direct`) | **36** | `0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 26, 28, 29, 31, 33, 34, 35, 36, 37, 38, 39, 40, 41` |
| Tương đương một phần (`partial`) | **6** | `10, 16, 21, 27, 32, 42` |
| Chưa xác minh tương đương (`unverified`) | **1** | `30` |
| **Tổng cộng** | **43** | **`0–42`** |

---

## 2. Danh sách văn bản pháp luật Việt Nam đã kiểm chứng (ngày kiểm tra: `2026-12-19`)

| # | Văn bản | Số hiệu | Cơ quan ban hành | Ngày ban hành | Ngày hiệu lực | Tình trạng hiệu lực & sửa đổi/thay thế | Nguồn chính thức |
|---:|---|---|---|---|---|---|---|
| 1 | Luật Trật tự, an toàn giao thông đường bộ | `36/2024/QH15` | Quốc hội khóa XV | `2024-06-27` | `2025-01-01` *(khoản 3 Điều 10 từ `2026-01-01`)* | **Đang có hiệu lực**; đã được sửa đổi, bổ sung một số điều bởi Luật `118/2025/QH15` từ `2026-07-01` | https://vanban.chinhphu.vn/ ; https://vbpl.vn/ |
| 2 | Luật sửa đổi, bổ sung một số điều của 10 luật có liên quan đến an ninh, trật tự | `118/2025/QH15` | Quốc hội khóa XV | `2025-12-10` | `2026-07-01` | **Đang có hiệu lực**; sửa đổi khoản 13 Điều 11 Luật `36/2024/QH15` (chuyển thẩm quyền ban hành QCVN về báo hiệu đường bộ từ Bộ GTVT sang Bộ Xây dựng) | https://vanban.chinhphu.vn/ |
| 3 | Thông tư ban hành Quy chuẩn kỹ thuật quốc gia về báo hiệu đường bộ (`QCVN 41:2024/BGTVT`) | `51/2024/TT-BGTVT` | Bộ Giao thông vận tải | `2024-11-15` | `2025-01-01` | **Đang có hiệu lực**; thay thế Thông tư `54/2019/TT-BGTVT` và `QCVN 41:2019/BGTVT`; chưa có quy chuẩn thay thế chính thức tính đến `2026-12-19` | https://vanban.chinhphu.vn/?docid=211908&pageid=27160 |
| 4 | Nghị định quy định xử phạt vi phạm hành chính về trật tự, an toàn giao thông trong lĩnh vực giao thông đường bộ; trừ điểm, phục hồi điểm giấy phép lái xe | `168/2024/NĐ-CP` | Chính phủ | `2024-12-26` | `2025-01-01` | **Đang có hiệu lực**; thay thế khung xử phạt trước đó; đã được sửa đổi, bổ sung một số điều bởi Nghị định `238/2026/NĐ-CP` từ `2026-08-15` | https://vanban.chinhphu.vn/?pageid=2716&docid=214041 |
| 5 | Nghị định sửa đổi, bổ sung một số điều của Nghị định số `168/2024/NĐ-CP` | `238/2026/NĐ-CP` | Chính phủ | `2026-06-26` | `2026-08-15` | **Đang có hiệu lực** | https://vanban.chinhphu.vn/ |

### Các điều khoản cốt lõi đã xác minh
- **Luật `36/2024/QH15`, Điều 11 (*Chấp hành báo hiệu đường bộ*):**
  - Khoản 1: quy định các loại báo hiệu đường bộ (hiệu lệnh người điều khiển giao thông, đèn tín hiệu, biển báo hiệu đường bộ, vạch kẻ đường, ...).
  - Khoản 2: quy định thứ tự ưu tiên chấp hành báo hiệu đường bộ.
  - Khoản 13 (đã sửa đổi bởi **Luật `118/2025/QH15`** từ `01/07/2026`): thẩm quyền ban hành QCVN về báo hiệu đường bộ thuộc **Bộ Xây dựng** (trừ hiệu lệnh người điều khiển giao thông).
- **`QCVN 41:2024/BGTVT` (ban hành kèm Thông tư `51/2024/TT-BGTVT`):**
  - **Chương 4 & Phụ lục B:** Ý nghĩa – Sử dụng biển báo cấm (`P.*`) và biển báo hết cấm (`DP.*`).
  - **Chương 5 & Phụ lục C:** Ý nghĩa – Sử dụng biển báo nguy hiểm và cảnh báo (`W.*`).
  - **Điều 34 & Phụ lục D:** Ý nghĩa – Sử dụng biển hiệu lệnh (`R.*`, gồm nhóm `R.301`, `R.302`, `R.303`).
  - **Phụ lục E:** Ý nghĩa – Sử dụng biển chỉ dẫn (`I.401`).
- **Nghị định `168/2024/NĐ-CP` (sửa đổi, bổ sung bởi Nghị định `238/2026/NĐ-CP`):**
  - **Điều 6** (xe ô tô và xe tương tự) và **Điều 7** (xe mô tô, xe gắn máy và xe tương tự) quy định khung xử phạt hành vi *"Không chấp hành hiệu lệnh, chỉ dẫn của biển báo hiệu, vạch kẻ đường"* (Điểm a Khoản 1 khi không thuộc các hành vi có chế tài chuyên biệt nặng hơn như đi ngược chiều, vượt quá tốc độ, đi vào đường cấm, gây tai nạn...).
  - **Nguyên tắc chống suy diễn xử phạt (Mục 8):** Hệ thống **không tự động suy ra hoặc hiển thị mức phạt tiền cố định chỉ từ ảnh hoặc `class_id`**, và **không khẳng định người lái xe vi phạm chỉ vì AI nhận diện được một biển báo trong ảnh**. Mỗi lớp tách bạch 4 lớp thông tin: *Ý nghĩa biển báo* (`description_vi`) · *Hành vi bị cấm/hạn chế* (`prohibition_vi`) · *Hướng dẫn tuân thủ* (`driver_action_vi`) · *Lưu ý phân biệt hành vi vi phạm và xử phạt* (`sanction_note_vi`).

---

## 3. Bảng ánh xạ đầy đủ 43 lớp GTSRB43 (`class_id` 0–42)

*Đã đối chiếu tên gốc, hình ảnh thực tế từ `reports/figures/gtsrb_sample_images.png`, ý nghĩa gốc GTSRB và quy chuẩn `QCVN 41:2024/BGTVT`.*

| ID | Tên gốc GTSRB (`original_name`) | Tên tiếng Việt hiển thị | Mã biển VN | Mức tương đương | Căn cứ `QCVN 41:2024/BGTVT` |
|---:|---|---|---|---|---|
| 0 | Speed limit (20 km/h) | Tốc độ tối đa cho phép 20 km/h | `P.127` | `direct` | Chương 4, Phụ lục B — P.127 |
| 1 | Speed limit (30 km/h) | Tốc độ tối đa cho phép 30 km/h | `P.127` | `direct` | Chương 4, Phụ lục B — P.127 |
| 2 | Speed limit (50 km/h) | Tốc độ tối đa cho phép 50 km/h | `P.127` | `direct` | Chương 4, Phụ lục B — P.127 |
| 3 | Speed limit (60 km/h) | Tốc độ tối đa cho phép 60 km/h | `P.127` | `direct` | Chương 4, Phụ lục B — P.127 |
| 4 | Speed limit (70 km/h) | Tốc độ tối đa cho phép 70 km/h | `P.127` | `direct` | Chương 4, Phụ lục B — P.127 |
| 5 | Speed limit (80 km/h) | Tốc độ tối đa cho phép 80 km/h | `P.127` | `direct` | Chương 4, Phụ lục B — P.127 |
| 6 | End of speed limit (80 km/h) | Hết tốc độ tối đa cho phép 80 km/h | `DP.134` | `direct` | Chương 4, Phụ lục B — DP.134 |
| 7 | Speed limit (100 km/h) | Tốc độ tối đa cho phép 100 km/h | `P.127` | `direct` | Chương 4, Phụ lục B — P.127 |
| 8 | Speed limit (120 km/h) | Tốc độ tối đa cho phép 120 km/h | `P.127` | `direct` | Chương 4, Phụ lục B — P.127 |
| 9 | No passing | Cấm vượt | `P.125` | `direct` | Chương 4, Phụ lục B — P.125 |
| 10 | No passing for vehicles over 3.5 metric tons | Cấm xe ô tô tải vượt (GTSRB > 3,5 tấn; tương đương một phần P.126) | `P.126` | **`partial`** | Chương 4, Phụ lục B — P.126 |
| 11 | Right-of-way at the next intersection | Giao nhau với đường không ưu tiên | `W.207a` | `direct` | Chương 5, Phụ lục C — W.207a |
| 12 | Priority road | Bắt đầu đường ưu tiên | `I.401` | `direct` | Phụ lục E — I.401 |
| 13 | Yield | Giao nhau với đường ưu tiên (Nhường đường) | `W.208` | `direct` | Chương 5, Phụ lục C — W.208 |
| 14 | Stop | Dừng lại (STOP) | `P.122` | `direct` | Chương 4, Phụ lục B — P.122 |
| 15 | No vehicles | Đường cấm | `P.101` | `direct` | Chương 4, Phụ lục B — P.101 |
| 16 | Vehicles over 3.5 metric tons prohibited | Cấm xe ô tô tải (GTSRB > 3,5 tấn; tương đương một phần P.106a / P.106b) | `P.106a / P.106b` | **`partial`** | Chương 4, Phụ lục B — P.106a, P.106b |
| 17 | No entry | Cấm đi ngược chiều | `P.102` | `direct` | Chương 4, Phụ lục B — P.102 |
| 18 | General caution | Nguy hiểm khác | `W.233` | `direct` | Chương 5, Phụ lục C — W.233 |
| 19 | Dangerous curve to the left | Chỗ ngoặt nguy hiểm vòng bên trái | `W.201a` | `direct` | Chương 5, Phụ lục C — W.201a |
| 20 | Dangerous curve to the right | Chỗ ngoặt nguy hiểm vòng bên phải | `W.201b` | `direct` | Chương 5, Phụ lục C — W.201b |
| 21 | Double curve | Nhiều chỗ ngoặt nguy hiểm liên tiếp (tương đương một phần W.202a / W.202b) | `W.202a / W.202b` | **`partial`** | Chương 5, Phụ lục C — W.202a, W.202b |
| 22 | Bumpy road | Đường lồi lõm | `W.221a` | `direct` | Chương 5, Phụ lục C — W.221a |
| 23 | Slippery road | Đường trơn | `W.222a` | `direct` | Chương 5, Phụ lục C — W.222a |
| 24 | Road narrows on the right | Đường bị thu hẹp về phía phải | `W.203c` | `direct` | Chương 5, Phụ lục C — W.203c |
| 25 | Road work | Công trường | `W.227` | `direct` | Chương 5, Phụ lục C — W.227 |
| 26 | Traffic signals | Giao nhau có tín hiệu đèn | `W.209` | `direct` | Chương 5, Phụ lục C — W.209 |
| 27 | Pedestrians | Người đi bộ (tương đương một phần W.224 — Đường người đi bộ cắt ngang) | `W.224` | **`partial`** | Chương 5, Phụ lục C — W.224 |
| 28 | Children crossing | Trẻ em | `W.225` | `direct` | Chương 5, Phụ lục C — W.225 |
| 29 | Bicycles crossing | Đường người đi xe đạp cắt ngang | `W.226` | `direct` | Chương 5, Phụ lục C — W.226 |
| 30 | Beware of ice/snow | Cảnh báo băng/tuyết (nhãn GTSRB — chưa có biển tương đương tại Việt Nam) | `null` | **`unverified`** | *Chưa xác minh / Không có biển tương đương* |
| 31 | Wild animals crossing | Thú rừng vượt qua đường | `W.231` | `direct` | Chương 5, Phụ lục C — W.231 |
| 32 | End of all speed and passing limits | Hết các hạn chế tốc độ và vượt (tương đương một phần DP.135 — Hết tất cả các lệnh cấm) | `DP.135` | **`partial`** | Chương 4, Phụ lục B — DP.135 |
| 33 | Turn right ahead | Các xe chỉ được rẽ phải (đặt trước nơi đường giao nhau) | `R.301d` | `direct` | Điều 34, Phụ lục D — R.301d |
| 34 | Turn left ahead | Các xe chỉ được rẽ trái (đặt trước nơi đường giao nhau) | `R.301e` | `direct` | Điều 34, Phụ lục D — R.301e |
| 35 | Ahead only | Các xe chỉ được đi thẳng | `R.301a` | `direct` | Điều 34, Phụ lục D — R.301a |
| 36 | Go straight or right | Các xe chỉ được đi thẳng và rẽ phải | `R.301f` | `direct` | Điều 34, Phụ lục D — R.301f |
| 37 | Go straight or left | Các xe chỉ được đi thẳng và rẽ trái | `R.301g` | `direct` | Điều 34, Phụ lục D — R.301g |
| 38 | Keep right | Hướng phải đi vòng sang phải | `R.302a` | `direct` | Phụ lục D — R.302a |
| 39 | Keep left | Hướng phải đi vòng sang trái | `R.302b` | `direct` | Phụ lục D — R.302b |
| 40 | Roundabout mandatory | Nơi giao nhau chạy theo vòng xuyến | `R.303` | `direct` | Phụ lục D — R.303 |
| 41 | End of no passing | Hết cấm vượt | `DP.133` | `direct` | Chương 4, Phụ lục B — DP.133 |
| 42 | End of no passing for vehicles over 3.5 metric tons | Hết cấm xe trên 3,5 tấn vượt (tương đương một phần DP.133 — Hết cấm vượt) | `DP.133` | **`partial`** | Chương 4, Phụ lục B — DP.133 |

---

## 4. Chi tiết các trường hợp Tương đương một phần và Không thể ánh xạ

### 4.1. Sáu lớp Tương đương một phần (`partial`)
1. **Class 10 (`No passing for vehicles over 3.5 metric tons` → `P.126`):** Cùng cấm xe tải nặng vượt xe cơ giới khác, nhưng GTSRB (Đức) tính ngưỡng `3,5 tấn` theo **tổng khối lượng toàn bộ cho phép**, còn `P.126` trong `QCVN 41:2024/BGTVT` tính theo **khối lượng chuyên chở > 3,5 tấn** ghi trên Giấy chứng nhận kiểm định.
2. **Class 16 (`Vehicles over 3.5 metric tons prohibited` → `P.106a / P.106b`):** GTSRB gắn ngưỡng cố định > 3,5 tấn không ghi số trên mặt biển, còn Việt Nam tách `P.106a` (cấm chung xe ô tô tải) và `P.106b` (ghi trị số khối lượng chuyên chở cụ thể, có gạch chéo đỏ).
3. **Class 21 (`Double curve` → `W.202a / W.202b`):** GTSRB gộp một lớp `Double curve` (ảnh mẫu rẽ trái trước), còn `QCVN 41:2024/BGTVT` tách thành `W.202a` (vòng trái trước) và `W.202b` (vòng phải trước).
4. **Class 27 (`Pedestrians` → `W.224`):** GTSRB cảnh báo chung người đi bộ (không có vạch kẻ đường trong hình vẽ), còn `W.224` của Việt Nam là *Đường người đi bộ cắt ngang* (có vạch sang đường, phạm vi cụ thể hơn).
5. **Class 32 (`End of all speed and passing limits` → `DP.135`):** `DP.135` Việt Nam là *Hết tất cả các lệnh cấm*, có phạm vi chấm dứt rộng hơn phạm vi *hết hạn chế tốc độ và cấm vượt* trong mô tả GTSRB.
6. **Class 42 (`End of no passing for vehicles over 3.5 metric tons` → `DP.133`):** `QCVN 41:2024/BGTVT` không có mã biển riêng cho *hết cấm xe tải vượt*; biển `DP.133` (*Hết cấm vượt*) dùng chung để chấm dứt hiệu lực cả `P.125` và `P.126`, kèm khác biệt về tiêu chí 3,5 tấn.

### 4.2. Trường hợp Không thể ánh xạ (`unverified`)
- **Class 30 (`Beware of ice/snow` — Cảnh báo băng/tuyết):** Không có mã biển báo độc lập mang biểu tượng bông tuyết/băng tuyết trong `QCVN 41:2024/BGTVT`. Đã giữ nguyên `vietnamese_sign_code: null`, `vietnamese_equivalence: null`, `legal_basis_vi: null`, `legal_documents: []`, `source_urls: []`, `verification_status: "unverified"`. Trên giao diện Streamlit hiển thị đúng thông báo chuẩn:
  > *"Chưa xác minh được căn cứ hoặc biển báo tương đương trong hệ thống pháp luật Việt Nam. Thông tin này chỉ nhằm giải thích ý nghĩa biển báo trong bộ dữ liệu GTSRB."*

---

## 5. Tích hợp vào Streamlit và các file mới / sửa đổi

### File mới tạo trong Phase 9
1. `src/gtsrb43/traffic_law.py`: kiểm định schema 43 lớp, chống bịa đặt mã/điều khoản trên lớp `unverified`, tính bảng tổng hợp 3 nhóm tương đương, chuẩn hóa view hiển thị an toàn cho UI và hỗ trợ nạp 1 ảnh mẫu minh họa cục bộ (từ `GTSRB_Final_Training_Images`, chỉ đọc, không dùng official test).
2. `tests/test_traffic_law_mapping.py`: 8 unit & integration tests kiểm tra toàn diện JSON 43 lớp, định dạng URL, hiệu lực văn bản, chặn hiển thị căn cứ giả trên lớp `unverified`, không hardcode mức phạt cố định, tích hợp UI, bảo toàn dự đoán model và Legacy58.
3. `PHASE9_VIETNAM_TRAFFIC_LAW_REPORT.md`: báo cáo này.

### File sửa đổi trong Phase 9 (tối thiểu, chỉ phục vụ dữ liệu & hiển thị Phase 9)
1. `data/gtsrb43/vietnamese_labels.json`: nâng cấp đầy đủ schema Phase 9 cho 43 lớp (`0–42`), giữ các trường tương thích ngược (`english_name`, `sign_group`, `safety_warning_vi`, `legal_basis_status`) và sửa URL `official_dataset_reference`.
2. `src/gtsrb43/model_loader.py`: nối `load_class_mapping()` qua `validate_law_mapping_payload()` để kiểm định chặt schema khi nạp.
3. `pages/1_GTSRB43_DT10.py`: chỉ cập nhật `_render_prediction()` và chú thích ở `render_introduction()` để hiển thị đầy đủ 9 mục thông tin Phase 9 (tên tiếng Việt + tên gốc, ảnh minh họa cục bộ, ý nghĩa, hướng dẫn người lái, hành vi bị cấm/hạn chế, phạm vi áp dụng, tình trạng tương đương & mã biển VN đã xác minh, căn cứ pháp luật + liên kết mở văn bản nguồn chính thức + ngày kiểm tra, thông báo chuẩn cho lớp chưa xác minh, và phân biệt ý nghĩa với xử phạt). Không thay đổi model selector, preprocessing, HOG-SVM score semantics hay điều kiện mô phỏng.
4. `tests/test_streamlit_gtsrb43.py`: cập nhật 2 dòng kiểm tra trong `test_mapping_is_a_separate_complete_43_class_namespace` để phản ánh trạng thái sau Phase 9 (Class 14 đã xác minh `P.122` / `direct`; Class 30 giữ `legal_basis_vi=None` / `Chưa xác minh`).

---

## 6. Kết quả kiểm thử, SHA-256 Audit & Git diff

- **Compile check (`python -m py_compile`):** **31 / 31** tệp Python biên dịch thành công (`EXIT=0`).
- **Full test & regression suite (`python -m unittest discover -s tests -p "test_*.py" -v`):**
  - **Tổng số test:** **43 / 43 PASS** (`0` Failed, `0` Skipped, `0` Error, `48.379s`)
  - Phase 3 (`test_prepare_gtsrb.py`): `4 / 4` PASS
  - Phase 4 (`test_hog_svm_pipeline.py`): `2 / 2` PASS
  - Phase 5 (`test_deep_cnn_pipeline.py`): `6 / 6` PASS
  - Phase 6 (`test_mobilenetv2_pipeline.py`): `6 / 6` PASS
  - Phase 7 + Legacy58 (`test_streamlit_gtsrb43.py`): `11 / 11` PASS
  - Phase 8 (`test_robustness_evaluation.py`): `6 / 6` PASS
  - Phase 9 (`test_traffic_law_mapping.py`): `8 / 8` PASS
- **SHA-256 Audit (11 / 11 tài sản trọng yếu KHÔNG ĐỔI):**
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
- **Bảo toàn & Cô lập:** Không train/fine-tune, không sửa checkpoint/manifest/Legacy58, **không sử dụng official test (`12,630` ảnh)**, không thay đổi kết quả Phase 4–8, **không commit/push Git**.

---

## 7. Những giới hạn của hệ thống

1. **Khác biệt quy chuẩn hình thức Đức (GTSRB) và Việt Nam (`QCVN 41:2024/BGTVT`):** Nhóm biển báo nguy hiểm Việt Nam dùng nền **vàng**, biển hết cấm `DP.*` có viền **xanh lam**, biển `P.106a/b` có **gạch chéo đỏ**, trong khi dữ liệu huấn luyện GTSRB đến từ Đức (tam giác nền trắng, không viền xanh ở biển hết cấm). Mô hình hiện học trên biển Đức GTSRB, không thay thế bộ dữ liệu biển báo thực tế Việt Nam.
2. **Giới hạn liên kết trực tiếp văn bản (`docid`):** Thông tư `51/2024/TT-BGTVT` (`docid=211908`) và Nghị định `168/2024/NĐ-CP` (`docid=214041`) có URL trỏ thẳng hồ sơ trên `vanban.chinhphu.vn`; đối với Luật `36/2024/QH15`, Luật `118/2025/QH15` và Nghị định `238/2026/NĐ-CP`, do không tự bịa `docid` chưa thấy nguyên văn từ trang đích, liên kết trỏ về cổng tra cứu chính thức `https://vanban.chinhphu.vn/` và `https://vbpl.vn/` kèm số hiệu chính xác để người dùng tra cứu.
3. **Không phải công cụ tư vấn pháp lý hay xử phạt tự động:** Hệ thống không có thông tin về phương tiện, tốc độ thực tế, vị trí tuyến đường, biển phụ đi kèm hoặc hành vi của người lái nên không xác định hành vi vi phạm hay mức phạt cụ thể.
4. **Tính thời điểm của pháp luật:** Thông tin hiệu lực được kiểm tra tại ngày `2026-12-19` và cần được rà soát lại nếu cơ quan có thẩm quyền (Quốc hội, Chính phủ, Bộ Xây dựng) ban hành văn bản sửa đổi/thay thế mới.

**Điểm dừng:** Phase 9 đã hoàn tất. Chưa bắt đầu Phase 10; chờ người dùng xác nhận.
