# PHASE 6 — MobileNetV2 Transfer Learning (GTSRB43)

## Kết luận

Huấn luyện và đánh giá chỉ sử dụng train/validation trong manifest decontaminated. Robustness được giữ nguyên cho Phase 8; official test không được nạp vào pipeline huấn luyện/đánh giá. Không có horizontal flip và validation không augmentation.

## Dữ liệu và kiểm tra split

- Manifest: `D:/xamp/KTHP_Thang/traffic-sign-recognition-app/data/processed/gtsrb43_track_split_seed42_decontaminated.csv`
- SHA-256: `d67b5745eeeab5fbd807faf59bafd033f2a456285295110da68bfd133778d761`
- Số lượng: train `31221`, validation `4140`, robustness `3840` (không dùng).
- 43 lớp, class_id 0–42; seed `42`.
- Track rò rỉ xuyên split: `0`; SHA ảnh trùng xuyên split: `0`.
- Manifest development chỉ chứa source `train`; không có official-test row. Không tạo split mới.

## Mô hình và preprocessing

- Backbone `tf.keras.applications.MobileNetV2`, ImageNet weights, `include_top=False`, alpha 1.0; input RGB 64×64×3; GAP → Dropout → Dense 128 ReLU → Dropout → Dense 43 Softmax.
- Kích thước 64×64 giữ nguyên độ phân giải đã dùng ở Phase 4/5 và nằm trên minimum input size hỗ trợ cho MobileNetV2; không resize lên 224 vì biển báo nhỏ và CPU/RAM hiện có hạn chế.
- Pillow RGB → bilinear resize 64×64 → float32 chia 255, tạo input `[0,1]`. Augmentation diễn ra trong miền `[0,1]`; `RandomContrast.value_range=(0,1)`. Sau đó model scale `[0,1]` về `[0,255]` và gọi `mobilenet_v2.preprocess_input` đúng một lần để tạo `[-1,1]`.
- Batch validation thực tế có pixel min/max `0.000000` / `1.000000`; model nhận input `[0,1]` và preprocessing nội bộ ánh xạ sang `[-1,1]`.
- Augmentation: rotation `0.03`, translation `0.05`, zoom `0.1`, contrast `0.1`; không flips. Chỉ được kích hoạt lúc training; validation/inference dùng `training=False`.

## Huấn luyện và phần cứng

- Giai đoạn A feature extraction: frozen backbone, Adam lr `0.001`, tối đa `10` epoch; EarlyStopping và ReduceLROnPlateau theo validation F1-macro.
- Giai đoạn B fine-tuning: mở tối đa `30` layer cuối, giữ BatchNormalization frozen; Adam lr `1e-05`, tối đa `8` epoch.
- Epoch hoàn tất: feature extraction `10`, fine-tuning `8`. Batch size `32`; tổng training seconds `2247.8201417000037`.
- Hardware: `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel`, logical CPU `16`, RAM tổng/khả dụng lúc khởi chạy `15.710990905761719` / `0.5703086853027344` GB; TensorFlow GPU devices `[]`.
- Best checkpoint: `models/gtsrb43/mobilenetv2/mobilenetv2_best.keras`; epoch `18`, chọn theo validation F1-macro. SHA-256 `92032817e99ce1e6e87e54a37e1f3462e8d38712770a423bac17685c56e49eb3`.
- Tham số MobileNetV2 toàn model: `2,427,499`; kích thước artifact `23,770,182` bytes.
- Checkpoint last và training state được ghi sau mỗi epoch; script tự resume từ `mobilenetv2_last.keras` nếu có state chưa hoàn tất.

## Kết quả validation (n=4,140)

- Accuracy: `0.53913043`
- Precision macro: `0.46116551`
- Recall macro: `0.45215116`
- F1-macro: `0.44887699`
- F1-weighted: `0.52730876`
- Kiểm tra: probability shape `[4140, 43]`, confusion matrix `43×43`, tổng `4140`; classification report có 43 lớp.
- Classification report theo lớp lưu ở `reports/phase6/mobilenetv2_validation_classification_report.csv` (precision/recall/F1/support); confusion matrix CSV và PNG được lưu riêng.

## Latency (CPU; preprocessing tách riêng)

- Batch validation (model warmed trước khi bấm giờ): 4140 ảnh / batch size 32, 130 batch; preprocessing `1.754846` s; model inference `24.788671` s; end-to-end `26.543517` s.
- Batch throughput: model-only `167.01` ảnh/s; end-to-end `155.97` ảnh/s.
- Single-image inference sau warm-up (n=150): mean/median/p95 model-only `0.275831` / `0.271037` / `0.307270` s; end-to-end mean/median/p95 `0.276569` / `0.271623` / `0.308160` s.
- HOG + LinearSVC Phase 4 báo cáo thời gian predict trên HOG feature đã trích sẵn; Deep CNN Phase 5 báo cáo pipeline PIL + model theo điều kiện riêng. Không coi latency/throughput ba phase là phép đo hoàn toàn đồng nhất.
- Kết quả MobileNetV2 hiện thấp hơn rõ rệt Phase 4/5 trên validation; vì vậy đây là thí nghiệm Transfer Learning được bàn giao, chưa nên thay thế các baseline tốt hơn. Không dùng robustness/official test để điều chỉnh cấu hình.

## So sánh ba mô hình

| model | accuracy | precision_macro | recall_macro | f1_macro | f1_weighted | validation_end_to_end_seconds | validation_end_to_end_seconds_per_image | validation_end_to_end_images_per_second | validation_model_inference_seconds | validation_model_inference_images_per_second | parameter_count | model_artifact_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Phase 4 — HOG + LinearSVC | 0.92029 | 0.914813 | 0.907472 | 0.90806 | 0.917623 | 0.046675 | 1.12742e-05 | 88698.4 | 0.046675 | 88698.4 | 75895 | 610147 |
| Phase 5 — Deep CNN | 0.986715 | 0.985863 | 0.980094 | 0.982005 | 0.986542 | 8.00968 | 0.00193471 | 516.875 | 6.63585 | 623.884 | 904075 | 11001582 |
| Phase 6 — MobileNetV2 Transfer Learning | 0.53913 | 0.461166 | 0.452151 | 0.448877 | 0.527309 | 26.5435 | 0.00641148 | 155.97 | 24.7887 | 167.012 | 2427499 | 23770182 |

Phase 5 caveat (không sửa kết quả cũ): audit `PHASE5_1_AUDIT_REPORT.md` xác nhận checkpoints Phase 5 giữ `RandomContrast.value_range=(0,255)` trong khi ảnh đã chuẩn hóa `[0,1]`, và augmentation khi training có thể vượt 1. Validation/inference không bật augmentation; metrics Phase 5 đã được tái lập. Giữ caveat này khi diễn giải bảng.
- Parameter count trong bảng tính số tham số của model (Phase 4 là coef/intercept LinearSVC; Phase 5 và 6 là trainable + non-trainable weights). Con số `Total params` trong summary Phase 5 có cộng optimizer slots; do đó không dùng trực tiếp con số đó để so sánh.

## Vấn đề phát sinh và xử lý

- TensorFlow 2.22 native Windows không hỗ trợ GPU; dù máy có RTX 3050, TensorFlow báo không có GPU devices. Dùng CPU batch 32, ghi checkpoint mỗi epoch và hoàn tất training không bị OOM.
- ImageNet MobileNetV2 weights đã có trong Keras cache và load thành công; Keras báo weights chuẩn 224×224 được nạp cho kiến trúc input 64×64. Smoke test forward đạt `(2,43)` và softmax sum xấp xỉ 1.
- VS Code test discovery không nhận dạng test file mới; fallback `python -m unittest discover -s tests -v` chạy toàn bộ suite và đạt 18/18.
- Validation F1-macro Phase 6 chỉ đạt `0.448877`, thấp hơn Phase 4/5; ghi nhận đây là kết quả hiện tại, giữ Phase 4/5 làm baseline mạnh hơn, không dùng robustness/official test để tinh chỉnh.

## Artifacts và kiểm thử

- Model best/last, metadata, training state/history, epoch CSV, model summary: `models/gtsrb43/mobilenetv2/` và `reports/phase6/`.
- Validation metrics JSON, 43-class report CSV, confusion matrix CSV/PNG, Phase 4/5/6 comparison CSV.
- Kiểm tra checkpoint reload: output shape `[4140, 43]`, max softmax row-sum error `1.1920928955078125e-07`; classification report 43 lớp; confusion matrix tổng `4140` validation rows.
- Python compile: PASS cho 4 file Phase 6 (module, train script, evaluate script, test file). Unit tests: PASS 18/18 (6 Phase 6 + 12 tests sẵn có). Reload checkpoint, 43 softmax outputs, row-sum error <1e-6, classification report 43 lớp và confusion matrix tổng 4.140 mẫu đều PASS.
- Legacy58 (`app.py`, `traffic_sign_model.keras`, `best_traffic_sign_model.keras`, `labels.csv`), Phase 4/5 models và manifest decontaminated không bị sửa.
- Official test: chưa sử dụng. Robustness: chưa sử dụng cho tuning/evaluation. Git: không commit/push.
