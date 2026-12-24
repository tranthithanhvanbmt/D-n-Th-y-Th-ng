# GITHUB UPLOAD REPORT — DỰ ÁN DT10

**Dự án:** Hệ thống Nhận diện Biển báo Giao thông & Cảnh báo Luật (DT10)  
**Ngày thực hiện:** `2026-12-19`  
**Thư mục cục bộ:** `d:\xamp\KTHP_Thang\traffic-sign-recognition-app`  
**Trạng thái:** **PASS** *(upload hoàn tất lên nhánh `main` không force push, bảo toàn cả lịch sử cục bộ và lịch sử khởi tạo trên GitHub, bảo toàn 14/14 SHA-256 tệp lõi, không upload dataset gốc hay thông tin nhạy cảm).*

---

## 1. Repository và nhánh đã upload

- **Repository đích (`origin`):** `https://github.com/tranthithanhvanbmt/D-n-Th-y-Th-ng.git`
- **Nhánh đích:** `main` (tracking `origin/main`)
- **Remote `origin` trước khi cập nhật:** `https://github.com/Al-Farhan-Seg/traffic-sign-recognition-app.git` *(đã cập nhật an toàn bằng `git remote set-url origin ...` sau khi kiểm tra repository đích).*
- **Phương thức đẩy:** `git push -u origin main` — fast-forward sạch `e8e027e..5e14591`, **không dùng `--force`**.

---

## 2. Commit Hash và bảo toàn lịch sử Git

Repository đích trên GitHub đã có sẵn 1 commit khởi tạo độc lập (`e8e027e — Initial commit`, chứa `README.md` 16 byte `# D-n-Th-y-Th-ng`), khác nhánh lịch sử với 10 commit cục bộ trước đó (`e131c1b..918fcc3`). Để bảo toàn tuyệt đối cả hai nhánh lịch sử và không ghi đè tùy tiện `README.md` trên GitHub:

| Vai trò commit | Hash đầy đủ | Hash ngắn | Thông điệp commit |
|---|---|---|---|
| **Commit đỉnh nhánh `main` đã push (`HEAD` & `origin/main`)** | `5e14591c3c5caa09b9338818e3c6deb69c04095d` | `5e14591` | `Merge origin/main to preserve initial GitHub repository history` |
| **Commit chính của DT10 (`HEAD^1`)** | `a12f228ee46c702fb0ec1717e43770bfd1e25671` | `a12f228` | `DT10: Complete traffic sign recognition and Vietnam traffic law project` |
| **Commit khởi tạo có sẵn trên GitHub (`HEAD^2`)** | `e8e027e74fce983e02fb504be4edbf8743d53335` | `e8e027e` | `Initial commit` |
| **Commit trước DT10 trên nhánh cục bộ** | `918fcc3...` *(chuỗi `e131c1b..918fcc3`)* | `918fcc3` | `Updated README.md with better markdown syntax` |

- Xung đột duy nhất khi hợp nhất (`add/add` trên `README.md`) đã được giải quyết thủ công bằng cách giữ nguyên tiêu đề `# D-n-Th-y-Th-ng` của GitHub, bổ sung tóm tắt dự án DT10 (Phase 3–10) và giữ nguyên toàn bộ nội dung `Traffic Sign Recognition App` (Legacy58) cùng phần trích dẫn GTSRB.

---

## 3. Các thư mục và tệp đã upload (`HEAD` = `227` tệp)

Toàn bộ tệp được staging chọn lọc theo từng nhóm (không dùng `git add .`):

| Thư mục / Nhóm | Số tệp | Dung lượng trong Git tree | Nội dung chính |
|---|---:|---:|---|
| Thư mục gốc `(root)` | `19` | `64.94 MB` (`68,097,550 B`) | `app.py`, `labels.csv`, `traffic_sign_model.keras`, `best_traffic_sign_model.keras`, `README.md`, `requirements.txt`, `.gitignore`, `.gitattributes`, `PROJECT_ANALYSIS.md`, `PHASE2_PLAN.md`, `PHASE4_HOG_SVM_REPORT.md`, `PHASE5_DEEP_CNN_REPORT.md`, `PHASE5_1_AUDIT_REPORT.md`, `PHASE6_MOBILENETV2_REPORT.md`, `PHASE7_STREAMLIT_REPORT.md`, `PHASE8_ROBUSTNESS_REPORT.md`, `PHASE9_VIETNAM_TRAFFIC_LAW_REPORT.md`, `PHASE10_FINAL_EVALUATION_REPORT.md`, `FINAL_HANDOVER_CHECKLIST.md` |
| `.devcontainer/` | `1` | `0.00 MB` (`1,014 B`) | `devcontainer.json` (tệp gốc dự án) |
| `pages/` | `1` | `0.02 MB` (`16,507 B`) | `pages/1_GTSRB43_DT10.py` (trang Streamlit đa mô hình GTSRB43 + mô phỏng + tra cứu luật VN) |
| `src/` | `12` | `0.10 MB` (`107,934 B`) | Toàn bộ package `src/gtsrb43/` (`deep_cnn.py`, `hog_features.py`, `hog_svm.py`, `image_processing.py`, `mobilenetv2.py`, `model_loader.py`, `official_test_evaluation.py`, `predictor.py`, `robustness_evaluation.py`, `traffic_law.py`, `__init__.py`) |
| `scripts/` | `12` | `0.22 MB` (`229,632 B`) | Toàn bộ script chuẩn bị dữ liệu, kiểm kê, audit trùng lặp, huấn luyện & đánh giá Phase 3–10 |
| `tests/` | `8` | `0.04 MB` (`41,251 B`) | Toàn bộ 8 bộ unit/integration tests (`46/46 PASS`) từ Phase 3 đến Phase 10 |
| `data/` *(phi-raw)* | `14` | `25.67 MB` (`26,915,149 B`) | `data/gtsrb43/vietnamese_labels.json`, `data/processed/gtsrb43_track_split_seed42*.csv`, 11 tệp manifest/audit trong `data/manifests/` (chỉ metadata & hash, **không có ảnh gốc**) |
| `models/` | `11` | `66.93 MB` (`70,184,591 B`) | Đủ 3 mô hình GTSRB43: `hog_svm` (`bundle.joblib`, `metadata.json`), `deep_cnn` (`best.keras`, `last.keras`, metadata, summary), `mobilenetv2` (`best.keras`, `last.keras`, metadata, state, summary) |
| `reports/` | `149` | `7.35 MB` (`7,708,323 B`) | `DATA_SOURCE_REVIEW.md`, `DATASET_REPORT.md`, `DUPLICATE_AUDIT_REPORT.md`, `reports/figures/` (6 biểu đồ thống kê), `reports/phase4/` (4), `reports/phase5/` (7), `reports/phase6/` (7), `reports/phase8_robustness/` (113), `reports/phase10_final/` (13) |
| **Tổng cộng (`HEAD`)** | **`227`** | **`165.27 MB` (`173,301,951 B`)** | **Đầy đủ mã nguồn, kiểm thử, báo cáo, manifest và toàn bộ checkpoint** |

---

## 4. Danh sách tệp/thư mục bị loại trừ và lý do

Toàn bộ các mục bị loại trừ đều **chỉ được ignore bởi `.gitignore` và vẫn được giữ nguyên trên ổ đĩa cục bộ** (không xóa bất kỳ tệp nào):

| Tệp / Thư mục loại trừ | Trạng thái trên đĩa | Lý do loại trừ |
|---|---|---|
| `data/raw/` (`data/raw/gtsrb/` — `51,889` tệp ảnh `.ppm`, CSV GT gốc và kho lưu trữ) | Còn nguyên | Dataset gốc GTSRB dung lượng lớn và không phân phối lại ảnh gốc trên GitHub (`DATA_SOURCE_REVIEW.md`, quy tắc Mục 4) |
| `reports/figures/gtsrb_sample_images.png` (`142,794 B`) | Còn nguyên | Lưới ảnh mẫu trích trực tiếp từ ảnh gốc GTSRB — đã quy định loại trừ khỏi Git từ Phase 3 (`README.md`, `DATA_SOURCE_REVIEW.md`) |
| `.venv/` | Còn nguyên | Môi trường ảo Python cục bộ (Windows), tái tạo bằng `requirements.txt` |
| `__pycache__/`, `*.py[cod]` | Còn nguyên | Bytecode biên dịch tạm thời của Python |
| `.env`, `.env.*`, `*.tmp`, `*.log`, `.idea/`, `.vscode/`, `.pytest_cache/`, `.mypy_cache/`, `.DS_Store`, `Thumbs.db` | Không phát sinh tệp nhạy cảm | Quy tắc chuẩn `.gitignore` chặn lộ bí mật và tệp tạm hệ thống |

**Kết quả quét thông tin nhạy cảm:** Đã quét 181 tệp văn bản theo mẫu PAT/API Key/Private Key/Bearer Token và kiểm tra tên tệp nhạy cảm → **`0` phát hiện**.

---

## 5. Dung lượng dữ liệu đã upload & Kiểm tra giới hạn tệp lớn GitHub

- **Tổng dung lượng cây `HEAD` đã đẩy:** **`165.27 MB`** (`173,301,951` bytes, 227 tệp).
- **Số tệp vượt ngưỡng 100 MB (giới hạn cứng GitHub):** **`0`**.
- **Số tệp vượt ngưỡng 50 MB (ngưỡng cảnh báo GitHub):** **`0`**.
- **Top 10 tệp lớn nhất trong `HEAD`:**

| # | Đường dẫn tệp | Dung lượng |
|---:|---|---:|
| 1 | `traffic_sign_model.keras` | `32.36 MB` (`33,933,998 B`) |
| 2 | `best_traffic_sign_model.keras` | `32.36 MB` (`33,933,998 B`) |
| 3 | `models/gtsrb43/mobilenetv2/mobilenetv2_best.keras` | `22.67 MB` (`23,770,182 B`) |
| 4 | `models/gtsrb43/mobilenetv2/mobilenetv2_last.keras` | `22.67 MB` (`23,770,182 B`) |
| 5 | `models/gtsrb43/deep_cnn/deep_cnn_best.keras` | `10.49 MB` (`11,001,582 B`) |
| 6 | `models/gtsrb43/deep_cnn/deep_cnn_last.keras` | `10.49 MB` (`11,001,582 B`) |
| 7 | `data/manifests/gtsrb_train_inventory.csv` | `9.81 MB` (`10,290,703 B`) |
| 8 | `data/processed/gtsrb43_track_split_seed42.csv` | `6.60 MB` (`6,916,969 B`) |
| 9 | `data/processed/gtsrb43_track_split_seed42_decontaminated.csv` | `6.60 MB` (`6,915,565 B`) |
| 10 | `data/manifests/gtsrb_test_inventory.csv` | `2.41 MB` (`2,531,790 B`) |

Toàn bộ 9 tệp checkpoint/metadata yêu cầu ở Mục 5 cùng `app.py` và `labels.csv` đều đủ điều kiện dung lượng và đã được upload nguyên vẹn lên GitHub mà không cần tách rời.

---

## 6. Kết quả kiểm tra SHA-256 các tệp lõi sau push (`14/14 MATCH`)

| Tệp lõi | SHA-256 sau push | Đối chiếu Phase 10 |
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
| `data/raw/gtsrb/GT-final_test.csv` *(cục bộ, không push)* | `58a660fab5465cce66d7334eb9422ae09ed16186ad4500766b59b5a077a1c12f` | MATCH |
| `data/manifests/gtsrb_test_inventory.csv` | `71aee9dc23ee533e9d9843db32cbfda78c9cbc203afde6fb6540c9bde0441e99` | MATCH |

---

## 7. Kết quả kiểm tra sau push

- **`git remote -v`:** `origin https://github.com/tranthithanhvanbmt/D-n-Th-y-Th-ng.git (fetch/push)` — **ĐÚNG URL**.
- **`git ls-remote origin main`:** `5e14591c3c5caa09b9338818e3c6deb69c04095d refs/heads/main` — **KHỚP TUYỆT ĐỐI VỚI `HEAD` CỤC BỘ**.
- **`git status` (trước khi ghi tệp báo cáo này):** `On branch main — Your branch is up to date with 'origin/main'. nothing to commit, working tree clean`.
- **`py_compile`:** `34/34` tệp Python biên dịch sạch (`0` lỗi).
- **Bảo toàn Legacy58 & Checkpoints:** Không có bất kỳ chỉnh sửa nào trên `app.py`, `labels.csv`, `traffic_sign_model.keras`, `best_traffic_sign_model.keras` và toàn bộ checkpoint GTSRB43.

---

## 8. Những lưu ý / vấn đề còn tồn tại

1. **Tệp báo cáo `GITHUB_UPLOAD_REPORT.md`:** Được tạo *sau* khi push hoàn tất để ghi nhận đúng commit hash `5e14591` và kết quả `git ls-remote`, nên hiện đang là tệp mới chưa commit trong thư mục cục bộ. Nếu bạn muốn đưa cả tệp báo cáo này lên GitHub, có thể thực hiện thêm một commit nhỏ chỉ chứa `GITHUB_UPLOAD_REPORT.md`.
2. **Tên thư mục báo cáo Phase 4–6 thực tế:** Cấu trúc dự án lưu kết quả Phase 4, 5, 6 tại `reports/phase4/`, `reports/phase5/`, `reports/phase6/` (và báo cáo Phase 3/3.1 tại `reports/DATASET_REPORT.md`, `reports/DATA_SOURCE_REVIEW.md`, `reports/DUPLICATE_AUDIT_REPORT.md`) — toàn bộ đã được upload nguyên cấu trúc để không phá vỡ đường dẫn tham chiếu trong code và test.
3. **Tái chạy huấn luyện/đánh giá từ ảnh gốc sau khi clone:** Vì `data/raw/gtsrb/` (`51,889` tệp) được loại trừ đúng quy định, máy mới khi clone repository về có thể chạy ngay giao diện Streamlit (`streamlit run app.py`) với đầy đủ 4 mô hình (Legacy58 + 3 mô hình GTSRB43), còn nếu muốn chạy lại script huấn luyện/đánh giá trên ảnh gốc thì cần tải lại bộ GTSRB từ nguồn chính thức ghi trong `reports/DATA_SOURCE_REVIEW.md`.

---

## 9. Lịch sử đồng bộ bổ sung sau bàn giao (Nhóm 3)

- **`a6ca2cd4b099fdeb7fe4d9805206facef385e6a6`** (`2026-12-24`) — `Đỗ Lâm Nhật Bình`: đồng bộ lên GitHub 6 tệp Việt hóa giao diện/tài liệu (`app.py`, `pages/1_GTSRB43_DT10.py`, `README.md`, `reports/DATASET_REPORT.md`, `reports/DUPLICATE_AUDIT_REPORT.md`) và `GITHUB_UPLOAD_REPORT.md`.
- **Cập nhật tiếp nối (`2026-12-24`)** — `Trương Kỳ Gia Bảo <suliv6546@gmail.com>`: bổ sung Mục 10 (*Giải thích thuật ngữ và từ viết tắt*) vào `README.md` và cập nhật lịch sử đồng bộ tại `GITHUB_UPLOAD_REPORT.md` mà không thay đổi mã nguồn, checkpoint, manifest hay dữ liệu gốc.
