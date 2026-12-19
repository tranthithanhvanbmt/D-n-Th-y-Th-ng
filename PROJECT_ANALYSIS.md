# PHÂN TÍCH DỰ ÁN VÀ KẾ HOẠCH NÂNG CẤP DT10

**Thời điểm kiểm kê:** 17/12/2026. **Phạm vi:** workspace hiện tại, tập trung vào repository này ở commit `918fcc3` và môi trường Python lân cận. Đây là kết quả **Phase 1**, chưa triển khai các phase nâng cấp.

## Tóm tắt dành cho sinh viên

1. Dự án hiện là ứng dụng **phân loại một ảnh biển báo** bằng Streamlit và CNN Keras; chưa phải hệ thống phát hiện biển báo trong toàn cảnh giao thông.
2. Hai tệp mô hình đều nhận ảnh RGB `224 × 224` và xuất **58 lớp**, không phải GTSRB 43 lớp. Không được thay bảng nhãn 58 lớp bằng bảng GTSRB rồi coi mô hình đã hỗ trợ GTSRB.
3. Không thấy dataset, notebook, mã huấn luyện, phân chia dữ liệu hoặc báo cáo đánh giá trong workspace dự án. Vì vậy chưa thể kết luận độ chính xác, nguồn dữ liệu huấn luyện hay chất lượng mô hình.
4. Giao diện và suy luận đã được kiểm thử kỹ thuật bằng ảnh tổng hợp trong bộ nhớ. Đây **không phải** kiểm thử độ chính xác nhận diện trên ảnh biển báo thật.
5. Đã tái hiện hai lỗi: ảnh hỏng gây ngoại lệ; chạy ứng dụng khi thư mục làm việc không phải thư mục dự án gây lỗi tìm tệp nhãn.

## 1. Tổng quan dự án

Repository gốc là một ứng dụng minh họa triển khai mô hình phân loại ảnh bằng Streamlit. Người dùng tải ảnh một biển báo, ứng dụng thay đổi kích thước ảnh, chạy mô hình Keras và hiển thị nhãn, điểm softmax cùng ba dự đoán đầu. Giao diện và tên nhãn hiện bằng tiếng Anh.

Phạm vi đã kiểm tra gồm các tệp hiện có, nội dung cấu hình của hai mô hình, trạng thái và tên tệp trong lịch sử Git, thông tin môi trường, cùng một số kiểm thử không làm thay đổi source. Không tìm thấy thêm mã huấn luyện hay dữ liệu trong lịch sử tên tệp của repository. Điều này không chứng minh tác giả chưa từng có các tài nguyên đó ở nơi khác.

## 2. Công nghệ và môi trường hiện tại

| Thành phần | Bằng chứng và vai trò |
|---|---|
| Python | Ngôn ngữ của [app.py](./app.py). |
| Streamlit | Tạo giao diện tải ảnh, nút dự đoán và bảng kết quả. |
| TensorFlow / Keras | Nạp và chạy CNN `.keras`. |
| Pillow | Đọc ảnh, chuyển RGB và resize. |
| NumPy, pandas | Chuyển ảnh thành mảng, sắp xếp điểm và đọc bảng nhãn. |
| [requirements.txt](./requirements.txt) | Khai báo năm thư viện trên nhưng **không khóa phiên bản**. |
| [devcontainer.json](./.devcontainer/devcontainer.json) | Môi trường container Python 3.11; đây không phải bằng chứng rằng ứng dụng đã được chạy trong container tại máy này. |

Kiểm thử trong phiên này dùng Python hệ thống **3.12.10**, TensorFlow **2.22.0**, Keras **3.15.1**, Streamlit **1.68.0**, NumPy **2.5.5**, pandas **3.1.2** và Pillow **13.0.0**. Đây là các phiên bản quan sát được trên máy kiểm thử, không phải tập phiên bản đã được dự án chính thức khóa hay chứng nhận cho mọi máy Windows.

Thư mục `.venv` nằm ở cấp workspace bên ngoài repository có thông tin Python **3.15.2** và tại thời điểm kiểm kê chỉ thấy `pip` trong `site-packages`; chưa thấy các gói ứng dụng tại môi trường này. Trình thông dịch Python 3.12 hệ thống đã được cấu hình cho phiên kiểm thử, không cài thêm gói.

## 3. Cấu trúc source code

Trước khi tạo báo cáo này, repository có tám tệp làm việc, không tính dữ liệu nội bộ `.git`:

```text
traffic-sign-recognition-app/
├── .devcontainer/devcontainer.json
├── .gitattributes
├── app.py
├── best_traffic_sign_model.keras
├── traffic_sign_model.keras
├── labels.csv
├── requirements.txt
└── README.md
```

| Tệp | Chức năng hiện tại |
|---|---|
| [app.py](./app.py) | Toàn bộ giao diện, tiền xử lý, nạp mô hình và suy luận. Đây là tệp Python duy nhất trong repository. |
| [best_traffic_sign_model.keras](./best_traffic_sign_model.keras) | Mô hình được ứng dụng nạp trực tiếp. |
| [traffic_sign_model.keras](./traffic_sign_model.keras) | Tệp mô hình còn lại, hiện không được `app.py` chọn. |
| [labels.csv](./labels.csv) | 58 dòng nhãn tiếng Anh, mã lớp từ 0 đến 57. |
| [README.md](./README.md) | Giới thiệu và hướng dẫn chạy cơ bản bằng tiếng Anh. |
| [.gitattributes](./.gitattributes) | Cấu hình chuẩn hóa dòng cho Git. |
| [.devcontainer/devcontainer.json](./.devcontainer/devcontainer.json) | Cấu hình môi trường phát triển và tự chạy Streamlit. |

Hai tệp `.keras` đều đang được Git theo dõi, mỗi tệp **33.933.998 byte** (khoảng 32,36 MiB). Chưa thấy `.gitignore`, notebook, tệp kiểm thử tự động, dữ liệu ảnh, mã EDA, mã huấn luyện hoặc tệp kết quả thực nghiệm. Không tự xóa hay thay đổi hai mô hình hiện có.

## 4. Quy trình hoạt động hiện tại

1. [app.py](./app.py) đặt đường dẫn tương đối đến mô hình `best_traffic_sign_model.keras` và bảng nhãn `labels.csv`.
2. Ứng dụng đọc bảng CSV, nạp mô hình bằng `tf.keras.models.load_model`; Streamlit cache các tài nguyên này.
3. Người dùng chọn tệp PNG, JPG hoặc JPEG; Pillow mở và hiển thị ảnh.
4. Khi nhấn **Predict**, ảnh được chuyển RGB, resize `224 × 224`, chuyển `float32` và thêm chiều batch. Mã giao diện không chia 255: mô hình tự thực hiện `Rescaling(1/255)`.
5. Mô hình xuất 58 điểm softmax. Chỉ số đầu ra được đổi qua danh sách `CLASS_NUMBERS` theo thứ tự chuỗi rồi tra `ClassId` trong CSV; kết quả chính và Top 3 được hiển thị.

Kiểm tra cho thấy danh sách trong code và CSV đều có đủ 58 mã duy nhất từ 0 đến 57. Tuy nhiên, **chưa có mã huấn luyện hoặc danh sách `class_indices` gốc để xác nhận thứ tự này thực sự khớp với từng đầu ra đã được huấn luyện**. Việc khớp số lượng và tập mã không chứng minh ngữ nghĩa nhãn là đúng.

## 5. Thuật toán và mô hình nhận diện

### 5.1. CNN hiện có

Cấu hình lưu trong cả hai tệp cho thấy cùng một kiến trúc `Sequential`:

```text
RGB 224×224
→ các lớp augmentation
→ Rescaling(1/255)
→ 4 khối Conv2D(ReLU) + MaxPooling2D
→ Flatten → Dense(64, ReLU) → Dropout(0,2)
→ Dense(128, ReLU) → Dense(58, softmax)
```

Bốn lớp tích chập có lần lượt 128, 64, 128 và 256 bộ lọc `3 × 3`; mô hình nạp được có **2.821.562 tham số**. Cấu hình biên dịch lưu trong tệp dùng Adam, `SparseCategoricalCrossentropy` và metric accuracy. Không thấy `BatchNormalization` hay kiến trúc MobileNetV2 trong cấu hình này; không có bằng chứng về lịch sử accuracy/loss hoặc callback huấn luyện kèm theo.

Kiểm tra nội dung tệp và các tensor mô hình đã nạp cho thấy hai tệp có cấu hình và trọng số mạng giống nhau; các tệp có mã băm khác nhau do nội dung lưu kèm khác. So sánh dữ liệu HDF5 cho thấy 29 tập dữ liệu khác nhau đều thuộc trạng thái optimizer; metadata thời gian lưu cũng khác. Vì vậy không nên coi đây là hai mô hình độc lập để so sánh chất lượng. Trạng thái optimizer khác nhau vẫn có thể quan trọng nếu tiếp tục huấn luyện, nên giữ cả hai tệp.

### 5.2. Augmentation đã lưu và lưu ý quan trọng

Cả hai mô hình chứa `RandomFlip(horizontal)`, `RandomRotation(factor=[-0.1, 0.1])`, `RandomZoom(0.2)` và thêm `RandomFlip(horizontal_and_vertical)`. Theo cách Keras định nghĩa `factor`, khoảng xoay được cấu hình tương đương khoảng **−36° đến +36°**, không nên mặc định là xoay nhẹ. Nguồn: [Keras RandomRotation](https://keras.io/api/layers/preprocessing_layers/image_augmentation/random_rotation/).

Đây là rủi ro nếu tái sử dụng trực tiếp mô hình ở **chế độ huấn luyện**: lật ngang có thể đổi ý nghĩa biển trái/phải và trái với yêu cầu DT10; lật dọc cũng cần tránh. Không có lịch sử huấn luyện để xác nhận chính xác các phép này đã được áp dụng như thế nào trước đây. Khi suy luận thông thường, các lớp augmentation này không hoạt động; điều đó phù hợp với [tài liệu RandomFlip của Keras](https://keras.io/api/layers/preprocessing_layers/image_augmentation/random_flip/) và đã được kiểm tra với ảnh thử bất đối xứng ở `training=False`. Không thay đổi mô hình gốc trong phase phân tích.

### 5.3. Giới hạn của điểm dự đoán

Giá trị đang ghi là **Confidence** thực chất là điểm softmax của lớp. Nó không tự bảo đảm là xác suất dự đoán đúng đã được hiệu chỉnh, nhất là với ảnh ngoài tập huấn luyện. Ứng dụng luôn chọn một trong 58 lớp; chưa có kiểm chứng khả năng nhận diện ảnh không có biển báo, biển chưa biết hoặc từ chối dự đoán khi không chắc chắn.

Chưa có HOG + LinearSVC, Random Forest hay MobileNetV2 trong source và các tệp mô hình hiện tại.

## 6. Dataset và nhãn

- Không tìm thấy ảnh dataset hoặc các tập train/validation/test trong workspace dự án. Không xác định được nguồn, phiên bản, giấy phép, số ảnh, phân bố lớp, chất lượng ảnh, độ trùng hay phân chia dữ liệu đã dùng để huấn luyện mô hình 58 lớp.
- [labels.csv](./labels.csv) có **58 mã duy nhất**, từ 0 đến 57. Có tám nhãn `Unknown1` đến `Unknown8` tại các mã 40, 41, 42, 45, 49, 52, 56, 57. Ba tên hiển thị trùng theo cặp mã: `Speed limit (40km/h)` (3, 18), `Speed limit (50km/h)` (4, 19), `Bicycles crossing` (30, 36). Tên trùng không tự chứng minh hai lớp gốc là một lớp; cần kiểm tra ảnh và tài liệu nguồn.
- [GTSRB chính thức](https://github.com/houbensebastian/GermanTrafficSignBenchmarks) là bài toán phân loại **43 lớp**; dữ liệu train được tổ chức theo các track gồm nhiều ảnh của cùng một biển vật lý. Hệ nhãn 58 lớp hiện tại **khác** hệ 43 lớp mục tiêu. Chưa xác minh được dataset 58 lớp thuộc nước hoặc nguồn nào, không tự gán tên nguồn.
- Chưa có cơ sở để vẽ phân bố ảnh, thống kê mất cân bằng, ảnh lỗi, ảnh trùng, confusion matrix hoặc báo cáo phân lớp. Các bảng và biểu đồ đó phải được tạo từ dữ liệu thực trong phase sau.

## 7. Chức năng đã có và còn thiếu

| Yêu cầu | Hiện trạng thực tế |
|---|---|
| Upload ảnh, xem ảnh, nút phân loại | Đã có và qua kiểm thử cơ học với ảnh tổng hợp. |
| Tên nhãn, điểm và Top 3 | Đã có cho hệ nhãn 58 lớp; Top 3 có `Class ID`. Chưa xác minh thứ tự nhãn theo dữ liệu huấn luyện gốc; điểm softmax chưa được hiệu chỉnh. |
| CNN | Có CNN 58 lớp; thiếu chứng cứ huấn luyện/đánh giá và chưa phù hợp trực tiếp cho GTSRB 43 lớp. |
| HOG + LinearSVC, MobileNetV2 | Chưa thấy. |
| Huấn luyện, augmentation đúng yêu cầu, callbacks, history | Không có mã hoặc lịch sử huấn luyện trong repository; augmentation lưu trong mô hình có phép lật không phù hợp yêu cầu mới. |
| EDA, phân chia dữ liệu, so sánh, confusion matrix | Chưa có dữ liệu hoặc mã/kết quả tương ứng. |
| Tiếng Việt, thông tin pháp luật, cảnh báo | Chưa có. Không có căn cứ để suy ra quy định hoặc mức phạt. |
| Kiểm thử độ bền, so sánh ba mô hình | Chưa có. |
| Phát hiện biển trong ảnh toàn cảnh, video hoặc webcam | Chưa có; ứng dụng hiện phân loại toàn bộ ảnh đầu vào thành một lớp. |

## 8. Ưu điểm

- Source nhỏ, luồng chạy dễ đọc; đã có giao diện Streamlit và cơ chế cache nạp mô hình.
- Có hai tệp mô hình có thể nạp cùng mã suy luận hiện tại; tiền xử lý resize/RGB và `Rescaling(1/255)` khớp với cấu hình đầu vào mô hình đang dùng.
- Có bảng nhãn riêng, mã lớp và Top 3; có thể giữ chức năng cũ trong khi bổ sung các lựa chọn mới theo từng dataset.
- Đã có repository Git và devcontainer; trước khi viết báo cáo, trạng thái Git của repository là sạch trên `main`.

## 9. Vấn đề, bằng chứng và mức ưu tiên

| Ưu tiên | Vấn đề | Bằng chứng / tác động |
|---|---|---|
| Cao | Không tương thích trực tiếp với GTSRB | Mô hình và nhãn hiện có 58 lớp; mục tiêu là 43 lớp khác. Không được ánh xạ chỉ bằng số `class_id`. |
| Cao | Thiếu dataset và nguồn huấn luyện | Không thể đo accuracy/F1, kiểm tra rò rỉ dữ liệu hay chứng minh mô hình nào tốt hơn. |
| Cao | Thứ tự đầu ra–nhãn chưa được chứng minh | `CLASS_NUMBERS` là danh sách được mã hóa cứng; không có `class_indices`/mã huấn luyện để kiểm chứng. |
| Cao khi huấn luyện tiếp | Hai lớp lật và xoay tới ±36° được lưu trong mô hình | Có thể sinh biến đổi không phù hợp ngữ nghĩa biển báo. Suy luận bình thường không kích hoạt augmentation. |
| Cao | Ảnh không hợp lệ gây lỗi | AppTest tải tệp `.png` có nội dung không phải ảnh, tái hiện `PIL.UnidentifiedImageError` tại `Image.open`. |
| Cao | Phụ thuộc thư mục làm việc | AppTest gọi ứng dụng bằng đường dẫn tuyệt đối từ thư mục cha, tái hiện `FileNotFoundError: labels.csv`; cả đường dẫn mô hình và nhãn đang tương đối. |
| Trung bình | Phụ thuộc không khóa phiên bản; `.venv` thiếu gói | Khó tái lập trên máy khác; cần thử và ghi phiên bản tương thích trước khi khóa. |
| Trung bình | Tên nhãn chưa đầy đủ, điểm chưa hiệu chỉnh | Tám nhãn `Unknown`, tên hiển thị trùng, và softmax không bảo đảm xác suất đúng. |
| Trung bình | Giới hạn giao diện và tài liệu | Chỉ có một trang tiếng Anh; README mô tả `traffic_sign_model.keras`, trong khi code dùng `best_traffic_sign_model.keras`; README còn ghi cần thêm confidence dù code đã có. |
| Trung bình | Cấu hình devcontainer tắt CORS và XSRF | Quan sát tại [devcontainer.json](./.devcontainer/devcontainer.json); cần đánh giá lại trước khi đưa dịch vụ ra mạng, không mặc định cấu hình này an toàn cho triển khai công khai. |
| Trung bình | Tệp mô hình lớn đã nằm trong Git | Hai tệp đang được theo dõi. Không tự xóa hoặc viết lại lịch sử; xác định phương án lưu trữ/giấy phép trước khi đưa thêm artifact lớn lên GitHub. |

## 10. Kiểm thử Phase 1 đã thực hiện

Các kiểm thử bên dưới là kiểm thử kỹ thuật thực tế, không dùng để công bố chất lượng nhận diện:

| Kiểm tra | Kết quả |
|---|---|
| Đọc mọi tệp nguồn/cấu hình và kiểm kê tệp | Hoàn tất cho tám tệp trước khi tạo báo cáo; không tìm thấy dataset, notebook hoặc mã huấn luyện trong repository. |
| Đối chiếu CSV và `CLASS_NUMBERS` | Cùng 58 mã duy nhất, không thiếu mã giữa hai danh sách; chưa chứng minh ý nghĩa/thứ tự huấn luyện gốc. |
| Nạp cả hai mô hình với Keras | Thành công trên Python 3.12; mỗi mô hình có đầu vào `(None, 224, 224, 3)`, đầu ra `(None, 58)`. |
| Suy luận | Cả hai chạy được với mảng ảnh tổng hợp; đầu ra hữu hạn, kích thước `(1, 58)` và tổng softmax xấp xỉ 1. Không tính accuracy. |
| Kiểm tra augmentation lúc suy luận | Với ảnh tổng hợp bất đối xứng và `training=False`, khối augmentation trả lại ảnh đầu vào không đổi. |
| Tiền xử lý | Chạy đúng hàm hiện có với ảnh `L` và `RGBA` trong bộ nhớ: đều cho mảng `float32` kích thước `(1, 224, 224, 3)`. |
| Streamlit AppTest | Khởi tạo, upload PNG tổng hợp, nhấn Predict và hiển thị bảng Top 3 gồm ba dòng thành công; không kiểm tra trực quan bằng trình duyệt hay ảnh biển báo thật. |
| Ảnh hỏng | Tái hiện một `UnidentifiedImageError`; ứng dụng chưa xử lý thân thiện. |
| Thư mục làm việc khác | Tái hiện `FileNotFoundError` với `labels.csv` khi kiểm thử ứng dụng từ thư mục cha. |
| Chẩn đoán editor | Không ghi nhận lỗi cho `app.py` tại thời điểm kiểm tra; điều này không thay thế kiểm thử chức năng. |
| Cảnh báo phụ thuộc | Streamlit 1.68.0 cảnh báo `use_container_width` đã bị deprecate; tại lần kiểm thử này giao diện vẫn chạy. |

Lần đầu chuẩn bị lệnh kiểm thử tạm có lỗi trích dẫn gây `NameError: VERSIONS` trong chính lệnh thử, không phải trong source dự án; lệnh đã được sửa và chạy lại thành công. Không có dataset thật nên chưa kiểm thử độ chính xác, hiệu năng, mất cân bằng, lỗi/trùng ảnh hoặc nhận diện trong điều kiện giao thông thực tế. Không chạy huấn luyện.

## 11. Kế hoạch nâng cấp chi tiết theo DT10

Các mục dưới đây là **đề xuất**, không phải chức năng đã triển khai. Chỉ bắt đầu Phase 2 sau khi được xác nhận. Giữ ứng dụng và mô hình cũ hoạt động, chỉ thêm tệp/module khi có trách nhiệm rõ ràng; tránh sao chép logic hay thay đổi cấu trúc tùy tiện.

### Phase 2 — Chốt kế hoạch và phạm vi

- Giữ chức năng cũ với nhãn **legacy 58 lớp**; tách rõ namespace dataset/phiên bản nhãn khỏi GTSRB 43 lớp. Không dùng chung `class_id` của hai dataset như thể cùng ngữ nghĩa.
- Xác minh nguồn, giấy phép, thứ tự nhãn gốc, khả năng dùng lại checkpoint và dữ liệu GTSRB. Do chưa biết nguồn 58 lớp, không dùng kết quả của checkpoint này làm điểm so sánh GTSRB 43 lớp.
- Chốt môi trường Windows, vị trí dữ liệu/model ngoài Git, phương án Colab và tiêu chí nghiệm thu; ghi quyết định trước khi sửa kiến trúc. Việc thêm nhánh xử lý riêng là cần thiết vì đầu ra và hệ nhãn cũ không tương thích trực tiếp với GTSRB.

### Phase 3 — Dataset, EDA và chia tập

- Lấy GTSRB từ nguồn có thể kiểm chứng, lưu dữ liệu gốc bất biến và ghi nguồn/giấy phép; kiểm tra đủ 43 mã lớp, nhãn, định dạng, ảnh lỗi, kích thước, số lượng theo lớp, mã băm trùng chính xác và ứng viên trùng gần. Không tự xóa ảnh gốc.
- Giữ tập test chính thức độc lập khi sử dụng bản phát hành có test riêng. Chia train/validation từ phần train, cố định seed và lưu manifest đường dẫn, nhãn, tập và mã băm. Khi có thông tin track, nhóm theo biển vật lý, ví dụ khóa `(class_id, track_id)`, để ảnh cùng track không nằm ở cả train và validation; kiểm tra trùng chéo với test. Có thể dùng [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) nếu đủ nhóm, ghi rõ giới hạn cân bằng lớp. Không giả định một bản dataset đã làm phẳng vẫn còn khôi phục được track.
- Tạo biểu đồ phân bố lớp và ảnh mẫu từ dữ liệu thực; ghi thống kê thực tế và các lỗi còn lại. Chỉ áp dụng augmentation sau khi chia, trên train: xoay/zoom nhẹ, sáng, contrast, Gaussian noise; **không lật ngang**. Không đưa ảnh tăng cường vào validation/test.

### Phase 4 — HOG + LinearSVC

- Xây dựng pipeline dùng chung lúc train và inference: grayscale → resize đã cấu hình → HOG → chuẩn hóa đặc trưng phù hợp → LinearSVC. Chỉ fit bộ chuẩn hóa trên train/các fold train; lưu pipeline, thứ tự lớp, cấu hình và phiên bản.
- Chọn siêu tham số bằng validation theo nhóm, không dùng test. Random Forest chỉ bổ sung nếu dữ liệu và kết quả thực nghiệm cho thấy cần thiết.
- `LinearSVC` cung cấp `decision_function`, không tự có xác suất đã hiệu chỉnh. Nếu cần xác suất/Top 3, dùng hiệu chỉnh thích hợp trên dữ liệu hiệu chỉnh độc lập hoặc các fold không trùng nhóm, ghi rõ phương pháp; nếu chưa hiệu chỉnh chỉ gọi là điểm quyết định. Tham khảo [CalibratedClassifierCV](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html).

### Phase 5 — Deep CNN 43 lớp

- Tận dụng hiểu biết và các khối CNN hiện có, nhưng tạo/huấn luyện nhánh 43 lớp riêng với Conv2D, BatchNormalization, ReLU, MaxPooling, Dropout, Dense và softmax. Không ghi đè hay gắn nhãn sai cho checkpoint 58 lớp.
- Đảm bảo pipeline mới không kế thừa các lớp lật ảnh đã lưu trong model cũ. Không dùng trọng số 58 lớp trong so sánh chuẩn nếu chưa xác minh được nguồn và nguy cơ chồng lấn tập test; có thể huấn luyện CNN 43 lớp độc lập để có phép so sánh rõ ràng.
- Chỉ augmentation trên train; dùng EarlyStopping, ModelCheckpoint, ReduceLROnPlateau; lưu cấu hình, seed, thứ tự lớp, lịch sử accuracy/loss và checkpoint thực tế. Chưa huấn luyện trong Phase 1.

### Phase 6 — MobileNetV2

- Nếu không có checkpoint GTSRB phù hợp đã được xác minh, xây dựng nhánh transfer learning với trọng số ImageNet, `include_top=False`, GlobalAveragePooling2D, Dropout và đầu phân loại 43 lớp; huấn luyện head rồi fine-tune có kiểm soát.
- Dùng `mobilenet_v2.preprocess_input` chính xác một lần theo hợp đồng đầu vào; hàm này đưa ảnh về khoảng `[-1, 1]`, không dùng nhầm `Rescaling(1/255)` của CNN cũ. Tham khảo [tài liệu Keras MobileNetV2](https://keras.io/api/applications/mobilenet/mobilenet_models/).
- Lưu model và metadata; có thể dùng Colab khi cần GPU, sau đó kiểm tra lại trên Windows. Không giả định đã tải sẵn trọng số ImageNet.

### Phase 7 — Nâng cấp Streamlit

- Giữ luồng upload/dự đoán cũ; thêm các trang tiếng Việt: tổng quan, nhận diện, độ bền, so sánh và tra cứu luật. Tái sử dụng tiền xử lý/suy luận thông qua giao diện chung nhưng giữ hợp đồng riêng của từng mô hình.
- Cho chọn mô hình sẵn có, hiển thị `class_id`, tên, nhóm, ý nghĩa và Top 3 nếu được hỗ trợ; phân biệt điểm softmax, điểm quyết định và xác suất đã hiệu chỉnh. Không giả vờ có kết quả khi model hoặc dữ liệu chưa sẵn sàng.
- Đề xuất sửa đường dẫn dựa trên thư mục chứa source, xử lý ảnh lỗi/tệp quá lớn và thông báo thiếu model/nhãn; giữ tương thích với luồng cũ. Kiểm thử upload PNG/JPEG, ảnh xám/RGBA, ảnh hỏng và chạy từ thư mục khác.

### Phase 8 — Kiểm thử độ bền

- Thêm motion blur, Gaussian blur, giảm sáng, Gaussian noise và xoay 10°/15°, có điều chỉnh cường độ; hiển thị trước/sau, dùng cùng ảnh biến đổi cho ba mô hình 43 lớp.
- Dùng seed và thông số công khai để tái lập; phép biến đổi kiểm thử chỉ tạo trong bộ nhớ hoặc lưu tách biệt, không đưa trở lại train/test gốc. Đánh giá theo điều kiện thực tế khi có dữ liệu và không khẳng định an toàn giao thông từ một ảnh demo.

### Phase 9 — Bảng ánh xạ và luật Việt Nam

- Tạo `config/class_mapping.json` và `config/traffic_laws.json` khi đã xác minh; định danh kèm dataset và phiên bản, không nhập nhằng 58 lớp cũ với GTSRB. Lưu tên gốc, tên tiếng Việt, nhóm, ý nghĩa, hướng dẫn, mức tương đương và nguồn.
- Với từng lớp GTSRB, đối chiếu hình dạng/ý nghĩa và văn bản Việt Nam có hiệu lực tại thời điểm tra cứu. Ghi rõ trường hợp chỉ tương tự một phần hoặc **chưa xác minh**; không mặc định có biển tương đương hoàn toàn.
- Quy định và mức phạt chỉ hiển thị nếu xác minh được nội dung, điều/khoản, phạm vi áp dụng, hiệu lực, ngày kiểm tra và nguồn chính thức. Nếu chưa xác minh, ghi rõ chưa có thông tin; không tự tạo mức phạt.

### Phase 10 — Đánh giá, kiểm thử và bàn giao

- Đánh giá HOG + LinearSVC, CNN 43 lớp và MobileNetV2 trên **cùng** test GTSRB đã giữ độc lập: accuracy, precision, recall, F1-macro, F1-weighted, confusion matrix và classification report; nêu lớp yếu và các cặp nhầm lẫn từ số liệu thật.
- Đo thời gian suy luận có khởi động, nêu phần tiền xử lý được tính hay tách riêng, batch, số lần lặp, phần cứng, CPU/GPU, phiên bản và thống kê thời gian phù hợp. Không so sánh các con số khác điều kiện như thể tương đương; không tính thời gian nạp model vào phép đo nóng trừ khi ghi riêng.
- Kiểm thử load model, mapping, upload, tiền xử lý, inference, augmentation không rò rỉ, biến đổi độ bền và giao diện; ghi rõ test nào đạt/chưa đạt. Hoàn thiện README tiếng Việt, cài đặt Windows, huấn luyện/Colab, sử dụng, demo và báo cáo thực nghiệm. Không đưa dataset lớn hoặc model mới lên Git nếu chưa cần; không xóa mô hình đang được theo dõi.

## 12. Bàn giao và checklist nghiệm thu Phase 1

**Tệp tạo:** [PROJECT_ANALYSIS.md](./PROJECT_ANALYSIS.md) — báo cáo hiện tại.  
**Tệp hiện có sửa:** không có.  
**Tệp xóa:** không có.  
**Huấn luyện/cài thêm thư viện:** không thực hiện.

- [x] Kiểm kê workspace dự án và đọc các tệp quan trọng.
- [x] Xác định luồng suy luận, kiến trúc và hệ 58 lớp hiện tại.
- [x] Kiểm tra mô hình, tiền xử lý, giao diện và tái hiện lỗi bằng kiểm thử kỹ thuật thực tế.
- [x] Ghi rõ dataset, kết quả và bằng chứng còn thiếu; không tạo số liệu thực nghiệm.
- [x] Lập kế hoạch theo thứ tự phase DT10, giữ chức năng cũ và phân biệt nhãn GTSRB/legacy.
- [ ] Kiểm chứng trên ảnh biển báo thật và dataset GTSRB: chưa có dữ liệu trong workspace.
- [ ] Sửa các lỗi và triển khai nâng cấp: để dành cho phase sau khi người dùng xác nhận.

**Điểm dừng:** chờ người dùng xác nhận trước khi chuyển sang Phase 2.
