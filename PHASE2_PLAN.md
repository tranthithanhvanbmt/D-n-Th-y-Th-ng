# DT10 — KẾ HOẠCH KỸ THUẬT PHASE 2

**Ngày lập:** 17/12/2026. **Trạng thái:** tài liệu kế hoạch; chưa triển khai các chức năng mới. Kế hoạch dựa trên việc đọc toàn bộ [PROJECT_ANALYSIS.md](./PROJECT_ANALYSIS.md), kiểm kê lại repository và tra cứu các nguồn được dẫn bên dưới.

## 1. Mục tiêu, phạm vi và nguyên tắc

- Giữ ứng dụng Streamlit hiện tại làm điểm vào; bảo toàn tính năng upload và dự đoán **legacy 58 lớp**.
- Thiết kế một pipeline **GTSRB 43 lớp** riêng để sau này huấn luyện, kiểm thử và so sánh HOG + LinearSVC, CNN, MobileNetV2.
- Không đổi ý nghĩa nhãn cũ; không xóa, thay thế hoặc ghi đè hai tệp mô hình gốc. Mô hình 58 lớp không được gọi là mô hình GTSRB.
- Không tải dữ liệu, cài thư viện, sửa ứng dụng hoặc huấn luyện trong Phase 2. Không công bố số đo chất lượng chưa thực nghiệm.
- Chỉ phân loại ảnh một biển báo/ảnh cắt; phát hiện vị trí biển trong toàn cảnh, video và webcam chưa có trong phạm vi triển khai đã xác nhận.

### Các quyết định thiết kế đã chốt

1. **Định danh lớp là cặp `(dataset_id, class_id)`**, không dùng số lớp đơn lẻ xuyên hai hệ: `legacy58` và `gtsrb43` là hai namespace độc lập.
2. Ứng dụng tiếp tục đọc [labels.csv](./labels.csv) và [best_traffic_sign_model.keras](./best_traffic_sign_model.keras) cho legacy; giữ cả [traffic_sign_model.keras](./traffic_sign_model.keras). Không tự suy diễn thứ tự nhãn huấn luyện gốc chưa được xác minh.
3. Ba mô hình mới cùng sử dụng một phiên bản GTSRB và một tập test chính thức giống nhau. Nhánh legacy được trình bày riêng, không đưa vào bảng so sánh 43 lớp.
4. Không lật ngang trong huấn luyện mới; cũng không lật dọc. Các lớp lật đã được lưu trong checkpoint legacy không bị sửa ở phase này; không tái sử dụng chúng trong pipeline huấn luyện mới.
5. Không augmentation trên validation/test. Kiểm thử biến dạng dùng ảnh do người dùng tải hoặc **tập robustness riêng**, cách ly từ trước với train/validation/test.
6. Giữ test chính thức bất biến; không chọn siêu tham số bằng test và không tạo số liệu giả. Các tỉ lệ, seed và thông số nêu dưới đây là **cấu hình dự kiến**, không phải số liệu đã đo.

## 2. Kiến trúc đề xuất và lý do

```mermaid
flowchart LR
    A[Ảnh người dùng] --> UI[Streamlit hiện tại, nâng cấp sau]
    UI --> L[Adapter legacy 58]
    L --> LM[Model và labels.csv gốc]
    UI --> G[Adapter GTSRB 43]
    G --> S[HOG + LinearSVC]
    G --> C[Deep CNN]
    G --> M[MobileNetV2]
    G --> MAP[Mapping GTSRB riêng]
    MAP --> LAW[Thông tin luật đã kiểm chứng]
    UI --> ROB[Biến đổi độ bền trong bộ nhớ]
    UI --> EVAL[Kết quả thực nghiệm đã lưu]
```

- Cần thêm **adapter theo dataset/mô hình** vì mô hình cũ có 58 đầu ra và thứ tự lớp riêng, còn GTSRB có 43 lớp và hợp đồng tiền xử lý khác. Điều này tránh thay thế hoặc gán lại nghĩa cho mô hình cũ.
- Thành phần dùng chung chỉ nên quản lý nạp tài nguyên, kiểm tra đầu vào, `dataset_id`, `class_id`, Top 3 và lỗi; mỗi adapter chịu trách nhiệm đúng thứ tự nhãn, kích thước, miền giá trị và kiểu điểm của mình. Không tạo bản sao ba luồng xử lý giống nhau.
- Hợp đồng kết quả dự kiến: `model_id`, `dataset_id`, `dataset_version`, `class_id`, tên lớp, danh sách Top K và `score_type` (`softmax`, `decision_score` hoặc `calibrated_probability`). Không chuyển điểm quyết định SVM thành phần trăm xác suất khi chưa hiệu chỉnh.
- Khi thiếu model, thứ tự lớp, mapping hoặc phiên bản không khớp, hiển thị trạng thái chưa sẵn sàng; **không tự chuyển sang dataset/model khác**.
- Tách phần mô tả lớp khỏi phần quy định pháp luật. Không lấy dự đoán GTSRB làm bằng chứng rằng biển có hiệu lực hoặc hoàn toàn tương đương tại Việt Nam.

## 3. Cấu trúc thư mục dự kiến

Các đường dẫn chưa tồn tại bên dưới chỉ là đề xuất cho phase sau; tạo vừa đủ theo nhu cầu, không di chuyển các tệp legacy.

```text
traffic-sign-recognition-app/
├── app.py                          # giữ điểm vào hiện tại
├── labels.csv                      # chỉ dùng cho legacy 58 lớp
├── best_traffic_sign_model.keras   # giữ nguyên
├── traffic_sign_model.keras        # giữ nguyên
├── PROJECT_ANALYSIS.md
├── PHASE2_PLAN.md
├── config/
│   ├── class_mapping.json          # GTSRB, có dataset_id/version rõ ràng
│   └── traffic_laws.json           # chỉ nội dung có trạng thái/nguồn kiểm chứng
├── dt10/                           # module dùng chung, chỉ tạo khi cần
│   ├── datasets.py                 # đọc manifest, phân chia và EDA
│   ├── models.py                   # adapter, hợp đồng tiền xử lý/suy luận
│   ├── evaluation.py               # metric và đo thời gian
│   ├── robustness.py               # biến đổi kiểm thử
│   └── traffic_laws.py             # tra cứu mapping có nguồn
├── scripts/                        # lệnh chuẩn bị/train/đánh giá, gọi module chung
├── tests/                          # kiểm thử tập trung cho các chức năng mới
├── data/
│   ├── raw/gtsrb/                  # bản gốc, không đưa ảnh vào Git
│   └── manifests/                  # manifest và metadata phiên bản
├── models/gtsrb/                   # checkpoint/pipeline 43 lớp, không đưa file lớn vào Git
└── results/gtsrb/                  # metric, biểu đồ và metadata từ chạy thật
```

- Có thể điều chỉnh tên hoặc gom module nếu thực tế cho thấy ít tệp hơn là đủ; không tạo khung rỗng hay chép logic huấn luyện vào nhiều nơi.
- Ở phase phù hợp, bổ sung quy tắc `.gitignore` có chọn lọc cho dữ liệu/model mới, cache và môi trường ảo. `.gitignore` **không** tự bỏ theo dõi các mô hình đã nằm trong Git; không dùng điều này làm lý do xóa tệp hoặc viết lại lịch sử.
- Kết quả nhỏ có thể lưu theo mã chạy, nhưng chỉ chia sẻ nếu quyền sử dụng dữ liệu và nội dung kết quả cho phép. Không tự đưa ảnh hay checkpoint lớn lên GitHub.

## 4. Quản lý mô hình, nhãn và nguồn gốc

| Nội dung | Legacy 58 | GTSRB 43 |
|---|---|---|
| Định danh | `legacy58` + mã trong CSV cũ | `gtsrb43` + `class_id` của bản GTSRB được chọn |
| Nhãn | [labels.csv](./labels.csv), giữ nguyên | `config/class_mapping.json` riêng; không sao chép đè CSV cũ |
| Model | Hai `.keras` gốc ở thư mục gốc | Pipeline HOG/SVM, CNN và MobileNetV2 lưu dưới `models/gtsrb/` |
| Đầu ra | Thứ tự `CLASS_NUMBERS` như ứng dụng cũ; độ đúng ngữ nghĩa chưa xác minh | Lưu thứ tự đầu ra–`class_id` cùng artifact và đối chiếu mapping |
| Kết quả | Tách riêng, không coi là phép đo GTSRB | Mỗi lần chạy có cấu hình, phiên bản và dữ liệu test cụ thể |

Metadata của mỗi model mới dự kiến gồm: `model_id`, `dataset_id`, phiên bản dữ liệu/manifest, đường dẫn và SHA-256 artifact, danh sách `class_id` theo thứ tự đầu ra, preprocessing, kích thước đầu vào, loại điểm, phiên bản thư viện, cấu hình/seed và nguồn pretrained nếu có. Khi nạp, kiểm tra số đầu ra và tập ID; báo lỗi nếu sai.

`class_mapping.json` dự kiến chỉ chứa dữ liệu GTSRB đã được đối chiếu nguồn: `dataset_id`, `dataset_version`, `class_id`, tên gốc, tên Việt nếu đã xác minh, nhóm, ý nghĩa, trạng thái xác minh và nguồn. `traffic_laws.json` tham chiếu bằng `(dataset_id, class_id)` cùng trạng thái, nguồn và thời điểm kiểm tra; không tạo 43 kết luận pháp lý chỉ dựa vào số lớp. Chưa tạo hai tệp này ở Phase 2.

## 5. Nguồn GTSRB và điều kiện sử dụng

### 5.1. Nguồn ưu tiên

1. [Trang benchmark GTSRB do nhóm phát hành duy trì](https://github.com/houbensebastian/GermanTrafficSignBenchmarks) mô tả bài toán phân loại 43 lớp, cấu trúc lớp/track và tài liệu trích dẫn.
2. [Kho lưu trữ GTSRB chính thức được benchmark liên kết](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html) liệt kê riêng `GTSRB_Final_Training_Images.zip`, `GTSRB_Final_Test_Images.zip` và `GTSRB_Final_Test_GT.zip`. **Ảnh test và ground truth test là hai gói khác nhau**; phải ghép đúng theo tên tệp, không đo trên test không nhãn.
3. Khi sử dụng trong báo cáo, dẫn công trình benchmark theo yêu cầu của trang nguồn: Stallkamp và cộng sự, *The German Traffic Sign Recognition Benchmark: A multi-class classification competition*, IJCNN 2011. Có thể tham khảo thêm bài năm 2012 được nguồn chính thức liệt kê.

Chỉ xem metadata trang web trong Phase 2; **chưa tải bất kỳ gói dataset nào**. Các bản mirror khác chỉ là phương án dự phòng sau khi đối chiếu nguồn, nội dung, phân chia và điều khoản riêng, không mặc định tương đương bản chính thức.

### 5.2. Giấy phép và lưu trữ

Tại thời điểm tra cứu, trang benchmark và trang lưu trữ đã xem chưa nêu rõ một giấy phép dataset có tên để khẳng định chính xác quyền sử dụng/tái phân phối. Vì vậy: **giấy phép dữ liệu chưa xác minh**; không tự gán MIT, GPL, Creative Commons hay khẳng định được phép phát hành lại. Kiểm tra điều khoản gốc và nguồn nắm quyền trước khi sử dụng/chia sẻ; việc trích dẫn bài báo không tự thay thế giấy phép.

Dự kiến lưu bản tải và giải nén bất biến trong `data/raw/gtsrb/` trên máy, không commit ảnh. Khi được phép thực hiện Phase 3, ghi URL nguồn, ngày lấy, tên tệp, kích thước, phiên bản và SHA-256 từng archive; đối chiếu checksum/chữ ký do bên phát hành cung cấp nếu có. SHA-256 tự tính chỉ là dấu vân tay để tái lập, không tự chứng minh nguồn đáng tin. Không sửa ảnh gốc và không trộn dữ liệu legacy với GTSRB.

## 6. Phân chia dữ liệu và chống rò rỉ

### 6.1. Tập dữ liệu và nhóm độc lập

- Giữ nguyên **official final test** và nhãn test chính thức, chỉ dùng cho đánh giá cuối đã định trước; không lấy test làm validation hay huấn luyện.
- Từ **official final training**, chia theo nhóm track/biển vật lý thành `train`, `validation` và `robustness` độc lập. Mục tiêu ban đầu khoảng **80% / 10% / 10% theo nhóm** với `seed=42`; tỉ lệ này là thiết kế, không phải kết quả đã quan sát. Cân bằng lớp theo số nhóm nếu khả thi và báo cáo tỉ lệ/số ảnh thực tế sau kiểm kê.
- Benchmark mô tả ảnh train được gom theo track của cùng biển vật lý. Xác minh quy tắc định danh track từ chính phiên bản archive trước khi dùng, với khóa chứa cả `class_id` và `track_id` để tránh trùng ID giữa lớp. Không chia ngẫu nhiên từng frame. Nếu không khôi phục được track đáng tin cậy, không tuyên bố đã chống rò rỉ; dùng nguồn chính thức còn metadata hoặc xin quyết định mới.
- Bảo đảm mỗi lớp có đủ nhóm cho các tập cần thiết. Nếu lớp hiếm không đủ, điều chỉnh tỉ lệ/chiến lược hoặc dùng nguồn robustness độc lập; không đưa cùng nhóm vào nhiều tập. Có thể dùng [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) khi điều kiện số nhóm cho phép.
- `robustness` là tập giữ riêng để đánh giá biến dạng, **không phải** validation hoặc official test; không được dùng ảnh/tập này để train, calibrate hay chọn checkpoint. Nếu không thể tạo tập độc lập hợp lệ, chỉ demo trên ảnh người dùng và ghi rõ chưa có đánh giá định lượng độ bền.

### 6.2. Manifest và kiểm tra chất lượng

Manifest phiên bản hóa dự kiến có `sample_id`, `dataset_id`, đường dẫn tương đối trong bản raw, `class_id`, `track_id` nếu có, `split`, kích thước và mã băm; lưu thêm seed, phiên bản script và quy tắc chia. Phân biệt `sample_id` với tên ảnh vì tên có thể trùng giữa thư mục. Ghi rõ nguồn ground truth và kiểm tra ghép test một-một theo tên ảnh.

1. Đọc ảnh/annotation, thống kê đủ 43 mã, số ảnh/lớp, kích thước, lớp thiếu và ảnh không đọc được; không tự sửa hoặc xóa file gốc.
2. Tìm trùng byte bằng SHA-256; có thể bổ sung băm pixel đã giải mã và tìm ứng viên gần giống. Kiểm tra cả trùng chéo train/validation/robustness/test; ngưỡng gần giống cần được giải thích và kiểm tra mẫu thủ công, không mặc định là cùng ảnh.
3. Nếu có trùng với official test, giữ test gốc; cách ly mẫu/nhóm train liên quan theo quy tắc ghi lại, không xóa test hoặc dùng nhãn test để chọn model. Các ảnh lỗi/test không ghép được nhãn phải được báo cáo và giải quyết, không âm thầm loại để làm đẹp metric.
4. Kiểm tra không giao nhau về sample, track và các trường hợp trùng đã xác minh. Lưu manifest cố định và dùng cùng tập cho ba mô hình; vẽ class distribution và sample images từ dữ liệu thực.

### 6.3. Augmentation và calibration

- Chỉ trên train sau khi đã chia: xoay/zoom nhẹ, thay đổi sáng/contrast và Gaussian noise trong miền giá trị hợp lệ; không lật ngang, không lật dọc. Validation/test dùng ảnh gốc với tiền xử lý suy luận xác định, không augmentation.
- Mọi bước học tham số dữ liệu, bao gồm chuẩn hóa đặc trưng, chỉ `fit` trên train hoặc train-fold. Nếu hiệu chỉnh xác suất LinearSVC, dùng tập calibration tách nhóm lấy từ train hoặc các fold **theo track trong train**; không fit bộ hiệu chỉnh trên validation/test và không dùng chia fold mặc định làm lẫn frame cùng track.

## 7. Kế hoạch ba mô hình

Mặc định, cả ba pipeline nhận cùng ảnh GTSRB đã được dataset cắt quanh biển, bao gồm phần viền có sẵn; mỗi model có thể resize theo hợp đồng riêng. Không dùng riêng tọa độ ground truth của test để cắt ảnh khi giao diện thực tế không có tọa độ đó. Nếu sau này thay đổi chính sách crop, phải chốt bằng validation trước khi đánh giá test và mô tả cách tạo crop tương ứng khi suy luận.

### 7.1. HOG + LinearSVC

1. Baseline dự kiến: ảnh → grayscale → resize cố định `64 × 64` → HOG → `StandardScaler` → `LinearSVC`; đóng gói cùng thứ tự lớp và tham số thành một pipeline có thể nạp lại. Kích thước/siêu tham số là điểm xuất phát để kiểm thử trên validation, không phải kết luận tối ưu.
2. Xử lý cường độ ảnh và tham số HOG nhất quán khi train và nhận ảnh upload; scaler chỉ fit trên train/fold train. Ghi version scikit-image/scikit-learn, seed, cấu hình, đường dẫn và hash artifact.
3. `decision_function` là điểm quyết định, không phải xác suất. Có thể xếp Top 3 theo điểm nhưng phải ghi rõ loại điểm; chỉ hiển thị xác suất nếu hiệu chỉnh độc lập và nêu phương pháp. Tham khảo [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html) và [CalibratedClassifierCV](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html).
4. Random Forest là tùy chọn nếu có lý do và kết quả validation thực tế; không cần thêm chỉ để đủ số lượng mô hình.

### 7.2. Deep CNN

- Xây dựng nhánh 43 đầu ra riêng dựa trên ý tưởng CNN cũ: các khối `Conv2D → BatchNormalization → ReLU → MaxPooling2D`, sau đó Dropout, Dense và softmax 43 lớp. Điểm xuất phát có thể là ảnh RGB `224 × 224` để thuận lợi tái sử dụng giao diện; kích thước cuối cùng phải được ghi lại và chọn bằng validation.
- Dự kiến nhận RGB `[0,255]`, đưa `Rescaling(1/255)` vào hợp đồng model một lần; không chia 255 ở cả giao diện lẫn model. Dùng augmentation train-only không flip, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau; lưu history accuracy/loss và artifact mới.
- Ưu tiên CNN 43 lớp huấn luyện độc lập để so sánh minh bạch. Không dùng checkpoint 58 lớp làm model 43 lớp; chỉ cân nhắc dùng lại trọng số như khởi tạo nếu sau này kiểm chứng được nguồn, quyền sử dụng và nguy cơ chồng lấn test. Giữ bản gốc nguyên vẹn.

### 7.3. MobileNetV2 transfer learning

- Điểm xuất phát: `MobileNetV2(weights="imagenet", include_top=False)` → GlobalAveragePooling2D → Dropout → Dense/softmax 43 lớp; đầu vào RGB và kích thước được ghi rõ.
- Giai đoạn 1 đóng băng backbone, huấn luyện head; giai đoạn 2 fine-tune một phần backbone với learning rate nhỏ nếu validation cho phép. Khi đổi `trainable`, compile lại; giữ BatchNormalization của backbone ở inference mode khi fine-tune theo [hướng dẫn Keras](https://keras.io/guides/transfer_learning/).
- Dùng `mobilenet_v2.preprocess_input` **đúng một lần**; phép này đưa pixel `[0,255]` về `[-1,1]`, khác CNN legacy. Xem [tài liệu MobileNetV2](https://keras.io/api/applications/mobilenet/mobilenet_models/).
- Trọng số ImageNet có thể cần tải trong phase huấn luyện tương lai. Chưa tải ở Phase 2; kiểm tra nguồn/cache, quyền sử dụng và ghi phiên bản/hash khi thực hiện.

## 8. Đánh giá và đo thời gian

Chốt pipeline, siêu tham số và checkpoint bằng train/validation trước; sau đó đánh giá một biến thể đã chọn của mỗi mô hình trên cùng official test không biến đổi. Không chọn lại model theo kết quả test. Nếu phải chạy lại vì sửa lỗi, ghi lý do và phiên bản kết quả.

| Hạng mục | Kế hoạch đo |
|---|---|
| Accuracy, precision, recall | Tính từ nhãn thật; báo cáo thêm theo lớp và `support`. |
| F1-macro, F1-weighted | Dùng cùng tập lớp và quy ước xử lý lớp không có dự đoán; không thay dữ liệu thiếu bằng số tự tạo. |
| Classification report | Bao gồm 43 mã theo thứ tự đã kiểm tra và số mẫu hợp lệ thực tế. |
| Confusion matrix | Hàng là nhãn thật, cột là nhãn dự đoán; lưu cả số đếm và phiên bản chuẩn hóa theo lớp nếu phù hợp. Rút các cặp nhầm/lớp yếu từ kết quả thật. |
| Thời gian suy luận | Cùng ảnh, batch 1, điều kiện CPU giống nhau cho cả ba; ghi kích thước đầu vào, số luồng, môi trường và phần cứng. Khởi động trước, đo nhiều lần bằng đồng hồ độ phân giải cao; báo median/p95 và số mẫu thực tế. |

Tách **thời gian tiền xử lý + suy luận nóng** khỏi thời gian nạp model/khởi động lạnh; mô tả chính xác điểm bắt đầu/kết thúc, loại I/O có tính hay không. Nếu đo GPU, đồng bộ/đọc kết quả trước khi dừng đồng hồ và báo riêng CPU/GPU, không coi chúng là cùng điều kiện. Không công bố bảng accuracy, F1 hay thời gian cho đến khi thực sự chạy.

## 9. Kế hoạch Streamlit tiếng Việt

1. **Tổng quan:** giới thiệu phạm vi phân loại, model sẵn có, nguồn dataset; thống kê chỉ lấy từ manifest/EDA thực tế, còn thiếu thì ghi chưa có.
2. **Nhận diện:** upload PNG/JPEG, xem ảnh, chọn model/dataset, phân loại, hiển thị `dataset_id`, `class_id`, tên, nhóm, ý nghĩa và Top 3 nếu model hỗ trợ. Legacy vẫn dùng nhãn cũ; mục chưa xác minh ghi rõ thay vì suy đoán.
3. **Độ bền:** thanh cường độ và xem ảnh trước/sau, so sánh ba model GTSRB khi đủ artifact tương thích; nếu thiếu model thì nêu rõ, không thay bằng legacy.
4. **So sánh mô hình:** đọc metric, biểu đồ và confusion matrix từ kết quả chạy thật; nếu chưa có thì hiển thị trạng thái chưa đánh giá.
5. **Luật giao thông:** nguồn gốc/ý nghĩa và hướng dẫn có trạng thái kiểm chứng; quy định, phạm vi và mức phạt chỉ hiện khi đã kiểm tra văn bản nguồn.

Trong phase triển khai, xử lý ảnh hỏng, giới hạn tệp hợp lý và định vị tài nguyên theo thư mục source thay vì phụ thuộc thư mục chạy; kiểm thử lại luồng legacy trước/sau. Những việc này **chưa được sửa trong Phase 2**.

## 10. Kế hoạch kiểm thử độ bền

- Các phép: motion blur, Gaussian blur, giảm sáng, Gaussian noise, xoay 10° và 15°; mỗi phép có thanh cường độ/phạm vi rõ ràng và thông số được lưu cùng kết quả nếu đo thực nghiệm.
- Xem ảnh nguyên và ảnh biến đổi; dùng **cùng một bản ảnh biến đổi** cho ba mô hình GTSRB. Cố định seed cho nhiễu và ghi kích thước ảnh để tái lập; phép xoay cần quy ước hướng, cách điền viền và kiểm tra nhãn còn hợp lệ.
- Với demo, xử lý ảnh người dùng trong bộ nhớ. Với phép đo định lượng, chỉ biến đổi tại thời điểm đánh giá trên tập `robustness` riêng; giữ ảnh gốc và official test/validation không biến đổi, không lưu ảnh biến đổi thành dữ liệu train. Không điều chỉnh hyperparameter dựa trên kết quả test/robustness.
- Kiểm tra mỗi phép ở cường độ 0 hoặc trường hợp tương đương; cùng seed sinh cùng kết quả, kiểu/dải pixel hợp lệ, cùng mẫu cho các model. Báo rõ khi biến dạng quá mạnh khiến không còn đủ căn cứ giữ nhãn gốc.

## 11. Tra cứu biển báo và quy định Việt Nam

1. Xác minh tên và ý nghĩa từng lớp GTSRB từ nguồn gốc ảnh/nhãn; giữ nguyên ngữ cảnh biển báo Đức, không suy ra biển Việt Nam từ ID.
2. Tra nguồn văn bản chính thức, chẳng hạn [Cơ sở dữ liệu quốc gia về văn bản pháp luật](https://vbpl.vn/) và [Cổng văn bản Chính phủ](https://vanban.chinhphu.vn/). Một điểm bắt đầu tra cứu là [hồ sơ Thông tư 51/2024/TT-BGTVT](https://vanban.chinhphu.vn/?docid=211908&pageid=27160) và tài liệu đính kèm về báo hiệu đường bộ; **phải kiểm tra tình trạng hiệu lực, sửa đổi/thay thế và bản áp dụng tại thời điểm sử dụng**, không coi liên kết này là xác nhận hiệu lực hiện tại.
3. Với từng biển, đối chiếu hình, điều kiện và ý nghĩa; phân loại `đã xác minh tương đương`, `tương tự một phần`, `không tương đương` hoặc `chưa xác minh`. Chỉ ghi nhận điều đã được đối chiếu, không tự động áp mã biển Việt Nam.
4. Mỗi mục lưu nguồn chính thức/URL, tên và số văn bản, điều/khoản/phụ lục liên quan, ngày hiệu lực, phạm vi, ngày kiểm tra và ghi chú. Mức phạt phải có nguồn đang áp dụng và đúng loại phương tiện/hành vi/điều kiện; nếu thiếu bằng chứng thì để **chưa xác minh**, không ghi con số.

Các cổng có thể thay đổi hoặc không truy cập được tại thời điểm kiểm tra; khi đó chưa công bố nội dung pháp lý cho mục tương ứng. Phase 2 không tạo ánh xạ hay kết luận pháp luật theo từng lớp.

## 12. Thư viện và môi trường dự kiến

| Thành phần | Hiện tại / kế hoạch |
|---|---|
| Python | Python hệ thống 3.12.10 đã chạy smoke test ở Phase 1. Đề xuất môi trường riêng Python 3.12 cho các phase sau; không xóa/ghi đè `.venv` Python 3.15 hiện có. |
| Đang khai báo | Streamlit, TensorFlow/Keras, Pillow, pandas, NumPy; [requirements.txt](./requirements.txt) hiện chưa khóa phiên bản. |
| Dự kiến bổ sung | `scikit-learn`, `scikit-image`, `joblib`, `matplotlib`, `seaborn` và công cụ test như `pytest`; chỉ cài khi triển khai thực sự cần. `scipy` khai báo trực tiếp nếu code dùng trực tiếp. |
| GPU | Ưu tiên Colab khi cần GPU theo yêu cầu; lưu cấu hình/checkpoint và kiểm tra nạp/inference trên Windows. Không giả định đã có GPU, quyền truy cập Colab hay trọng số ImageNet. |
| Tái lập | Chỉ khóa phiên bản sau khi kiểm thử tương thích thực tế; ghi Python, hệ điều hành, CPU/GPU, seed, commit, hash dữ liệu/model. Không coi môi trường toàn cục hiện tại là bảo đảm chạy trên mọi máy. |

Không cài hoặc nâng cấp thư viện, không tạo môi trường mới trong Phase 2.

## 13. Thứ tự thực hiện và checklist nghiệm thu từng phase

### Phase 2 — Lập kế hoạch

- [x] Đọc toàn bộ phân tích Phase 1, kiểm kê repository và phân biệt hai namespace nhãn.
- [x] Lập kiến trúc, nguồn dữ liệu, phương án chia tập, ba mô hình, đánh giá, giao diện, độ bền và tra cứu pháp luật.
- [x] Kiểm tra cấu trúc tài liệu và các liên kết tệp tương đối; nguồn GTSRB có link chính thức, giấy phép còn ghi chưa xác minh.
- [x] Kiểm tra Git không có thay đổi ở tệp đang theo dõi; SHA-256 của hai model trùng với kết quả kiểm tra trước đó.
- [x] Không tải dataset, cài thư viện, sửa source hoặc huấn luyện. Việc duy nhất tạo mới là tài liệu kế hoạch.

### Phase 3 — Dataset và EDA

- [ ] Trước khi tải vào repository, thêm quy tắc `.gitignore` có chọn lọc cho dữ liệu mới hoặc chọn vị trí ngoài repository; kiểm tra quy tắc bỏ qua mà không bỏ theo dõi model cũ.
- [ ] Sau khi được xác nhận, kiểm tra điều kiện nguồn/lưu trữ rồi lấy đúng ba gói final chính thức; ghi provenance/hash, không commit ảnh.
- [ ] Đối chiếu 43 lớp, annotation và GT test; thống kê lỗi/trùng/mất cân bằng và tạo biểu đồ từ dữ liệu thật.
- [ ] Khôi phục track đáng tin cậy; lập manifest train/validation/robustness theo nhóm, test chính thức riêng và kiểm tra không rò rỉ.
- [ ] Báo tệp tạo/sửa, kiểm thử và vấn đề chưa giải quyết; không bắt đầu huấn luyện nếu dữ liệu/nhãn chưa đạt.

### Phase 4 — HOG + LinearSVC

- [ ] Thực hiện pipeline grayscale → resize → HOG → scaler → LinearSVC; lưu model, cấu hình và thứ tự lớp riêng.
- [ ] Kiểm tra tiền xử lý train/inference giống nhau; scaler và calibration chỉ fit trên dữ liệu train/fold train phù hợp, không dùng validation/test để fit và không lẫn track.
- [ ] Đánh giá validation, kiểm thử nạp lại và hiển thị đúng kiểu điểm; báo kết quả thực tế, không bịa số.

### Phase 5 — Deep CNN

- [ ] Xây dựng CNN 43 lớp với Conv2D, BatchNormalization, ReLU, MaxPooling, Dropout, Dense, softmax; không ghi đè legacy.
- [ ] Augmentation chỉ train, không flip; có callbacks, checkpoint và history thực tế.
- [ ] Kiểm tra nạp lại, đầu ra 43 lớp, mapping/preprocessing và đánh giá validation; ghi môi trường/cấu hình.

### Phase 6 — MobileNetV2

- [ ] Dùng ImageNet pretrained, `include_top=False`, GAP, Dropout, head 43 lớp và fine-tuning có kiểm soát.
- [ ] Kiểm tra preprocess `[-1,1]` đúng một lần, BatchNormalization và model nạp lại; lưu provenance, history và kết quả validation.
- [ ] Nếu dùng Colab, kiểm tra checkpoint được nạp trên Windows mà không thay đổi hai model cũ.

### Phase 7 — Streamlit

- [ ] Bổ sung các trang tiếng Việt, bộ chọn model/dataset và trạng thái thiếu artifact; giữ luồng legacy.
- [ ] Tái hiện và xử lý ảnh hỏng, đường dẫn; kiểm thử upload, Top 3, mapping theo namespace và lỗi thiếu model.
- [ ] So sánh giao diện trước/sau và kiểm thử bằng Streamlit; không giả lập metric để trình chiếu.

### Phase 8 — Độ bền

- [ ] Thêm đủ blur, sáng, nhiễu, xoay 10°/15° với thanh điều chỉnh và ảnh trước/sau.
- [ ] Kiểm tra khả năng tái lập, dùng cùng ảnh biến đổi cho ba model; giữ validation/test gốc bất biến.
- [ ] Chỉ báo đánh giá định lượng nếu có tập robustness độc lập, nhãn và kết quả thực tế.

### Phase 9 — Mapping và luật Việt Nam

- [ ] Kiểm chứng nguồn nghĩa GTSRB và mức tương đương từng biển; trạng thái chưa rõ phải hiển thị chưa xác minh.
- [ ] Kiểm tra văn bản gốc, tình trạng hiệu lực và phạm vi; không tự điền mức phạt.
- [ ] Kiểm thử `(dataset_id, class_id)`, link nguồn, trường bắt buộc và trường hợp thiếu dữ liệu; không thay nhãn legacy.

### Phase 10 — Đánh giá tổng thể và bàn giao

- [ ] Đánh giá ba model 43 lớp trên cùng official test đã khóa; tạo metric, confusion matrix, phân tích nhầm lẫn và thời gian đo thật.
- [ ] Kiểm thử regression legacy, load model, upload, EDA, mapping, UI và độ bền trên Windows; liệt kê lỗi chưa xử lý.
- [ ] Cập nhật README, hướng dẫn cài/chạy/Colab/demo, báo cáo thực nghiệm và cách tái lập; kiểm tra không đưa dữ liệu/model lớn mới lên Git.

Sau mỗi phase: liệt kê file tạo/sửa, giải thích chức năng, chạy kiểm thử phù hợp, báo kết quả thực tế, lỗi còn tồn tại và checklist nghiệm thu.

## 14. Rủi ro và cách xử lý

| Rủi ro | Cách xử lý dự kiến |
|---|---|
| 58 và 43 lớp trùng số ID nhưng khác nghĩa | Namespace bắt buộc; kiểm tra mapping và số đầu ra khi nạp, không fallback chéo. |
| Không rõ thứ tự nhãn/nguồn legacy | Giữ nguyên chức năng cũ nhưng ghi chưa kiểm chứng; tìm dữ liệu/mã gốc nếu người dùng có. |
| GTSRB chưa xác minh giấy phép | Ghi trạng thái chưa rõ, kiểm tra nguồn/chủ sở hữu trước sử dụng và tái phân phối; không tự gán giấy phép. |
| Frame cùng track hoặc ảnh trùng lọt sang tập khác | Chia theo nhóm, audit hash/trùng gần, giữ test gốc; dừng tuyên bố chống rò rỉ nếu không xác định được track. |
| Augmentation đã lưu trong model cũ có flip | Chỉ dùng legacy cho inference như cũ; pipeline mới không kế thừa các lớp lật. |
| Kết quả sai do preprocess/nhãn hoặc thiếu model | Lưu hợp đồng từng model, kiểm tra output/ID, không chia 255 hai lần hoặc dùng nhầm MobileNet preprocess. |
| Quy định hoặc mức phạt hết hiệu lực/không tương đương | Kiểm tra nguồn chính thức và thời điểm; hiển thị chưa xác minh khi thiếu chứng cứ. |
| Hệ thống chỉ phân loại ảnh đã có biển | Không quảng bá là phát hiện biển trong video/đường phố hay dùng làm căn cứ xử phạt tự động. |
| Khác biệt môi trường Windows/Colab | Môi trường riêng, phiên bản/hash, thử nạp trên Windows; không ghi đè `.venv` hoặc model gốc. |

## 15. Bàn giao, xác nhận và bước tiếp theo

### Quyết định đã chốt

- Tách legacy 58/GTSRB 43 theo namespace; giữ nguyên source, nhãn và cả hai model cũ.
- Dùng nguồn GTSRB chính thức làm lựa chọn ưu tiên; tách test chính thức và chia theo track, với tập robustness riêng.
- Xây dựng ba model 43 lớp và đánh giá trên cùng test; không flip, không augmentation validation/test, không số liệu giả.
- Chỉ tạo tài liệu trong Phase 2; chưa triển khai, chưa tải dữ liệu, chưa cài gói và chưa huấn luyện.

### Những vấn đề còn cần người dùng xác nhận hoặc cung cấp

1. **Cho phép bắt đầu Phase 3 hay chưa.** Đề xuất dùng `data/raw/gtsrb/` trong repository cho bản dữ liệu local và không đưa ảnh lên Git; nếu muốn lưu trên ổ khác, cung cấp đường dẫn trước khi tải.
2. Nếu có dataset, notebook hoặc `class_indices` đã dùng cho mô hình 58 lớp, cung cấp vị trí để kiểm chứng nhãn legacy; việc này không bắt buộc để lập pipeline GTSRB riêng.
3. Khi tới huấn luyện, xác nhận điều kiện dùng Colab/GPU nếu có; nếu không có thì lập phương án CPU dựa trên tài nguyên thực tế.

Vấn đề **giấy phép GTSRB** và **hiệu lực văn bản pháp luật** vẫn cần xác minh từ chủ nguồn/văn bản chính thức; đây là việc cần kiểm chứng, không thể giải quyết chỉ bằng việc người dùng đồng ý. Tỉ lệ nhóm và cấu trúc tệp dự kiến cần được kiểm tra lại sau khi có dữ liệu thực.

### Bước tiếp theo

1. Chờ người dùng xác nhận Phase 3 và vị trí dữ liệu nếu khác đề xuất.
2. Kiểm tra nguồn/điều kiện sử dụng; thực hiện kiểm kê, EDA, tách nhóm và manifest như checklist Phase 3.
3. Sau đó lần lượt thực hiện Phase 4 → 5 → 6 → 7 → 8 → 9 → 10, kiểm thử và báo cáo sau mỗi phase.

**Bàn giao Phase 2:** tạo [PHASE2_PLAN.md](./PHASE2_PLAN.md); không sửa/xóa file hiện có. **Điểm dừng: chờ người dùng xác nhận Phase 3.**
