# PHASE4_HOG_SVM_REPORT

## 1) Mục tiêu
- Xây dựng baseline đầu tiên cho nhánh GTSRB43 bằng HOG + LinearSVC.
- Chỉ dùng split train/validation từ manifest decontaminated, không dùng official test để phát triển mô hình.

## 2) Dataset và manifest sử dụng
- Manifest: `data/processed/gtsrb43_track_split_seed42_decontaminated.csv`
- SHA-256 manifest: `d67b5745eeeab5fbd807faf59bafd033f2a456285295110da68bfd133778d761`
- Số mẫu theo split: train=31221, validation=4140, robustness=3840
- Split được giữ nguyên theo Phase 3.1 (decontaminated), không tạo lại split mới.

## 3) Preprocessing
- Ảnh đầu vào được đọc từ đường dẫn `relative_path` trong manifest.
- Chuyển ảnh sang grayscale (mode `L`).
- Resize cố định về `64x64` trước khi trích HOG.
- Pipeline preprocessing giống nhau cho train và validation.

## 4) Cấu hình HOG
- orientations: `9`
- pixels_per_cell: `(8, 8)`
- cells_per_block: `(2, 2)`
- block_norm: `L2-Hys`
- transform_sqrt: `True`
- Kích thước feature matrix: train=(31221, 1764), validation=(4140, 1764)

## 5) Cấu hình LinearSVC
- Mô hình: `sklearn.svm.LinearSVC`
- class_weight: `balanced`
- max_iter: `6000`, tol: `1e-4`, random_state: `42`
- Grid C thử nghiệm: `0.1, 0.5, 1.0, 2.0, 5.0`
- Tiêu chí chọn cấu hình: `F1-macro` cao nhất trên validation (nếu hòa thì xét Accuracy).
- C tốt nhất: `0.1`

## 6) Quá trình huấn luyện
- Fit model chỉ trên split train (31,221 ảnh).
- Đánh giá từng cấu hình C trên split validation (4,140 ảnh).
- Không dùng robustness để chọn hyperparameter; không dùng official test trong Phase 4.

| C | Accuracy | F1-macro | F1-weighted | Precision-macro | Recall-macro |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.920290 | 0.908060 | 0.917623 | 0.914813 | 0.907472 |
| 0.5 | 0.913043 | 0.898691 | 0.910224 | 0.905436 | 0.898665 |
| 1.0 | 0.912077 | 0.897596 | 0.909430 | 0.905238 | 0.896687 |
| 2.0 | 0.910386 | 0.896042 | 0.907799 | 0.904352 | 0.894591 |
| 5.0 | 0.907488 | 0.891966 | 0.904758 | 0.897145 | 0.892354 |

## 7) Kết quả validation
- Accuracy: `0.920290`
- Precision (macro): `0.914813`
- Recall (macro): `0.907472`
- F1-macro: `0.908060`
- F1-weighted: `0.917623`
- Classification report đầy đủ ở cuối báo cáo và file CSV kết quả.

## 8) Confusion matrix
- Kích thước: `43 x 43`
- File biểu đồ: `reports/figures/phase4_hog_svm_confusion_matrix_validation.png`

## 9) Các lớp nhận diện tốt và kém
### Nhóm tốt nhất (Top-5 theo F1)
- Class 42: F1=1.0000, Precision=1.0000, Recall=1.0000, Support=30
- Class 32: F1=1.0000, Precision=1.0000, Recall=1.0000, Support=30
- Class 22: F1=1.0000, Precision=1.0000, Recall=1.0000, Support=30
- Class 12: F1=0.9976, Precision=0.9953, Recall=1.0000, Support=210
- Class 13: F1=0.9929, Precision=0.9905, Recall=0.9952, Support=210

### Nhóm kém nhất (Bottom-5 theo F1)
- Class 40: F1=0.0000, Precision=0.0000, Recall=0.0000, Support=30
- Class 5: F1=0.7480, Precision=0.7302, Recall=0.7667, Support=180
- Class 2: F1=0.7737, Precision=0.7642, Recall=0.7833, Support=240
- Class 0: F1=0.7755, Precision=1.0000, Recall=0.6333, Support=30
- Class 34: F1=0.8039, Precision=0.9762, Recall=0.6833, Support=60

## 10) Inference latency
- Tổng thời gian dự đoán validation: `0.046675` giây
- Trung bình mỗi ảnh: `0.00001127` giây/ảnh
- Throughput: `88698.45` ảnh/giây

## 11) Đường dẫn model và metadata
- Bundle model: `models/gtsrb43/hog_svm/hog_svm_bundle.joblib`
- Metadata: `models/gtsrb43/hog_svm/hog_svm_metadata.json`
- Validation metrics JSON: `reports/phase4/hog_svm_validation_metrics.json`
- Validation classification report CSV: `reports/phase4/hog_svm_validation_classification_report.csv`
- Reload-eval validation: `reports/phase4/hog_svm_validation_reload_eval.json`
- Reload-eval robustness (chỉ để tham chiếu hậu kiểm, không dùng tuning): `reports/phase4/hog_svm_robustness_eval.json`

## 12) Kết quả kiểm thử
- PASS: `python -m py_compile` cho các file mới (src/gtsrb43 + scripts + test).
- PASS: Unit test `tests/test_hog_svm_pipeline.py` (2 tests).
- PASS: Unit test hồi quy `tests/test_prepare_gtsrb.py` (4 tests).
- PASS: Train script kiểm tra đúng split counts và class ID 0–42 trước khi huấn luyện.
- PASS: Tải lại model bundle và đánh giá lại trên validation.
- PASS: Dự đoán mẫu sau reload (validation): true=0, pred=5.
- PASS: Dự đoán mẫu sau reload (robustness): true=0, pred=0.

## 13) Hạn chế của HOG + LinearSVC
- Là đặc trưng thủ công nên dễ giảm chất lượng khi biến đổi hình ảnh mạnh (blur/noise/illumination).
- Linear decision boundary có thể chưa đủ tốt cho các cặp lớp dễ nhầm.
- LinearSVC không cho xác suất trực tiếp, muốn confidence chuẩn cần calibration bổ sung.

## 14) Đề xuất cho Phase 5
- Triển khai Deep CNN (BatchNorm/Dropout) trên cùng split decontaminated để so sánh công bằng với baseline HOG+SVM.
- Giữ nguyên policy: không dùng official test để tuning.

## Appendix — Validation classification report (43 lớp)
```
              precision    recall  f1-score   support

           0     1.0000    0.6333    0.7755        30
           1     0.9025    0.8875    0.8950       240
           2     0.7642    0.7833    0.7737       240
           3     0.8792    0.8733    0.8763       150
           4     0.9452    0.9857    0.9650       210
           5     0.7302    0.7667    0.7480       180
           6     1.0000    0.9833    0.9916        60
           7     0.8448    0.9800    0.9074       150
           8     0.9338    0.8467    0.8881       150
           9     0.8704    0.9400    0.9038       150
          10     0.9537    0.9810    0.9671       210
          11     0.9632    0.8733    0.9161       150
          12     0.9953    1.0000    0.9976       210
          13     0.9905    0.9952    0.9929       210
          14     0.9565    0.9778    0.9670        90
          15     0.9672    0.9833    0.9752        60
          16     1.0000    0.9333    0.9655        60
          17     0.9907    0.8917    0.9386       120
          18     0.9664    0.9583    0.9623       120
          19     0.9667    0.9667    0.9667        30
          20     0.8621    0.8333    0.8475        30
          21     0.8333    1.0000    0.9091        30
          22     1.0000    1.0000    1.0000        30
          23     0.9355    0.9667    0.9508        60
          24     1.0000    0.8333    0.9091        30
          25     0.9304    0.9800    0.9545       150
          26     0.9643    0.9000    0.9310        60
          27     0.8824    1.0000    0.9375        30
          28     0.9167    0.9167    0.9167        60
          29     0.9565    0.7333    0.8302        30
          30     0.8955    1.0000    0.9449        60
          31     0.9368    0.9889    0.9622        90
          32     1.0000    1.0000    1.0000        30
          33     1.0000    0.9833    0.9916        60
          34     0.9762    0.6833    0.8039        60
          35     0.9831    0.9667    0.9748       120
          36     0.8333    1.0000    0.9091        30
          37     0.9677    1.0000    0.9836        30
          38     0.9676    0.9952    0.9812       210
          39     0.9375    1.0000    0.9677        30
          40     0.0000    0.0000    0.0000        30
          41     0.9375    1.0000    0.9677        30
          42     1.0000    1.0000    1.0000        30

    accuracy                         0.9203      4140
   macro avg     0.9148    0.9075    0.9081      4140
weighted avg     0.9183    0.9203    0.9176      4140
```
