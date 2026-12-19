# PHASE 3 — KIỂM TRA NGUỒN DỮ LIỆU GTSRB

**Ngày kiểm tra ban đầu:** 17/12/2026. **Ngày cập nhật:** 18/12/2026. **Trạng thái cập nhật:** tiếp tục Phase 3 trong phạm vi học tập, nghiên cứu và thực nghiệm do người dùng xác nhận; quyền phân phối lại ảnh chưa được xác nhận.

## 0. Bằng chứng và phạm vi được bổ sung trước khi tải

Người dùng cung cấp trích dẫn sau từ mục Citation của [trang Dataset GTSRB chính thức](https://benchmark.ini.rub.de/gtsrb_dataset.html):

> “The data is free to use. However, we cordially ask you to cite the following publication if you do:”

**Mức độ xác minh:** đây là nguyên văn **do người dùng cung cấp**; tại lần kiểm tra trước, URL chính thức chuyển hướng sang trang benchmark được duy trì mới và bản lưu trữ lịch sử không truy cập được, nên chưa đối chiếu trực tiếp được nguyên văn lịch sử trong phiên đó. Bản ghi thứ cấp được dẫn ở mục 4 có nội dung tương ứng, còn [metadata kho chính thức](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html) mô tả dùng gói train/test cho model. Không coi sự xác nhận của người dùng là giấy phép do nhà phát hành cấp, cũng không gán tên giấy phép cho ảnh.

Người dùng xác nhận tiếp tục Phase 3 với phạm vi **học tập, nghiên cứu, thực nghiệm và lưu cục bộ**; trích dẫn Stallkamp và cộng sự (2011); không đăng lên GitHub, đóng gói hoặc phân phối lại ảnh gốc. **Quyền phân phối lại ảnh vẫn chưa được xác nhận.** GPLv2 được nhắc trong nguồn thứ cấp là của phần mềm Result Analysis Application, không tự áp dụng cho dữ liệu ảnh. Nếu xuất hiện điều khoản mới mâu thuẫn với phạm vi này, dừng và báo cáo.

Trích dẫn do nhà phát hành yêu cầu và người dùng cung cấp:

```bibtex
@inproceedings{Stallkamp-IJCNN-2011,
  author = {Johannes Stallkamp and Marc Schlipsing and Jan Salmen and Christian Igel},
  booktitle = {IEEE International Joint Conference on Neural Networks},
  title = {The {G}erman {T}raffic {S}ign {R}ecognition {B}enchmark: A multi-class classification competition},
  year = {2011},
  pages = {1453--1460}
}
```

Tại thời điểm cập nhật này, các gói vẫn **chưa được tải**; các mục dưới đây lưu lại tình trạng của lần dừng trước, không đại diện cho kết quả sau khi tiếp tục.

## 1. Kết luận và điều kiện dừng tại lần kiểm tra trước

Đã xác định được nguồn benchmark và kho lưu trữ GTSRB chính thức. Kho này mô tả các gói dùng cho huấn luyện và kiểm thử, nhưng trong các trang chính thức đã xem **chưa tìm thấy điều khoản đầy đủ xác định rõ phạm vi sử dụng cho đồ án và quyền phân phối lại**. Không thể suy ra các quyền đó chỉ từ việc tệp được đăng công khai hoặc từ giấy phép của bản sao bên thứ ba.

Theo điều kiện dừng của người dùng, **chưa tải, chưa giải nén và chưa đưa dataset vào dự án**. Chưa thể làm EDA, kiểm tra track, tạo manifest hay chia tập từ dữ liệu thực. Điều này không có nghĩa dataset bị cấm sử dụng: trạng thái chính xác là **chưa xác minh đầy đủ**.

## 2. Kiểm tra repository trước thay đổi

| Hạng mục | Kết quả kiểm tra thực tế |
|---|---|
| Thư mục dự án | `D:\xamp\KTHP_Thang\traffic-sign-recognition-app` |
| Branch | `main`, theo dõi `origin/main`. |
| Remote | `origin` trỏ đến [repository trên GitHub](https://github.com/Al-Farhan-Seg/traffic-sign-recognition-app). |
| Thay đổi có trước | [PROJECT_ANALYSIS.md](../PROJECT_ANALYSIS.md) và [PHASE2_PLAN.md](../PHASE2_PLAN.md) chưa được Git theo dõi/commit. Đã thông báo trước khi tạo báo cáo này; không commit, xóa hay ghi đè các tệp đó. |
| `.gitignore` | Chưa có trong thư mục repository. Do đang dừng trước khi tải dữ liệu, chưa tạo hoặc thay đổi `.gitignore`; chưa chạy `git check-ignore`. |
| Cấu hình cũ | [app.py](../app.py) vẫn trỏ đến model và nhãn legacy; [requirements.txt](../requirements.txt) và cấu hình devcontainer hiện có được giữ nguyên. |
| Dữ liệu GTSRB local | Chưa có `data/raw/gtsrb/` tại thời điểm kiểm tra. |

### Kiểm tra tính toàn vẹn model

Cả hai model đều dài **33.933.998 byte**. SHA-256 tại đầu Phase 3 khớp kết quả đã lưu từ các phase trước:

| Tệp | SHA-256 |
|---|---|
| [best_traffic_sign_model.keras](../best_traffic_sign_model.keras) | `4CC69FEBA4B96B10776CB29062079EAA03CA09C908C5FF0A83DD090DB8DED2C8` |
| [traffic_sign_model.keras](../traffic_sign_model.keras) | `629055FE10757AA97B689F139433C1ABA77C3146D7287243FDB2BF7AB5089E28` |

Không sửa, thay thế hoặc xóa hai model. SHA-256 khớp kiểm chứng nội dung tệp không đổi, **không** tự chứng minh chất lượng dự đoán hay giao diện đang chạy.

## 3. Nguồn gốc các gói dự kiến

- [Website benchmark được yêu cầu kiểm tra](https://benchmark.ini.rub.de/?sectinotallow=gtsrb&subsectinotallow=dataset) hiện chuyển hướng đến [trang benchmark do người duy trì công bố](https://github.com/houbensebastian/GermanTrafficSignBenchmarks). Trang mô tả GTSRB là bài toán phân loại 43 lớp; ảnh training được nhóm theo track. Đây là mô tả của nhà phát hành, **chưa phải số liệu thống kê dataset local**.
- Trang benchmark liên kết tới [kho lưu trữ ERDA/SID chính thức](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html). Metadata kho ghi tác giả Johannes Stallkamp, Marc Schlipsing, Jan Salmen và Christian Igel; đồng thời liệt kê riêng các gói sau:

| Gói trong metadata chính thức | Mô tả theo nguồn | Kiểm tra thực tế |
|---|---|---|
| `GTSRB_Final_Training_Images.zip` | Ảnh và annotation thuộc official training. | Đã thấy tên trong metadata; **chưa tải hoặc kiểm tra nội dung tệp**. |
| `GTSRB_Final_Test_Images.zip` | Ảnh và annotation official test, không có lớp ground truth trong gói ảnh. | Đã thấy tên trong metadata; **chưa tải hoặc kiểm tra nội dung tệp**. |
| `GTSRB_Final_Test_GT.zip` | Ground truth mở rộng có lớp cho test. | Đã thấy tên trong metadata; **chưa tải hoặc kiểm tra nội dung tệp**. |

URL nguồn cho cả ba gói là [trang metadata kho GTSRB](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html). Chưa có kích thước, mã băm hay kiểm chứng tính toàn vẹn thực tế của từng gói vì không tải chúng.

## 4. Điều kiện sử dụng: bằng chứng và giới hạn tại lần kiểm tra trước

| Câu hỏi | Bằng chứng quan sát được | Trạng thái |
|---|---|---|
| Mục đích của gói train/test | Metadata kho chính thức chỉ dẫn dùng gói train để huấn luyện và gói test để kiểm thử model. | Đã xác minh **mô tả mục đích**, chưa xác minh toàn bộ điều khoản quyền sử dụng. |
| Sử dụng cho đồ án/học tập | Các trang chính thức hiện đã xem không trình bày đầy đủ điều kiện cấp quyền cụ thể cho trường hợp đồ án, các giới hạn và việc công bố hình ảnh trong báo cáo. | **CHƯA XÁC MINH ĐẦY ĐỦ** theo điều kiện dừng của người dùng. |
| Phân phối lại ảnh/dataset | Chưa thấy điều khoản rõ ràng về phạm vi hoặc điều kiện phân phối lại trên metadata kho/trang benchmark đã kiểm tra. | **CHƯA XÁC MINH**; không tự đưa dữ liệu lên GitHub. |
| Giấy phép có tên | Chưa tìm được văn bản cấp phép dataset có tên và phạm vi rõ ràng trong hai nguồn chính thức đã xem. | **CHƯA XÁC MINH**; không gán MIT, GPL, CC BY hay giấy phép khác. |
| Trích dẫn | Trang benchmark chính thức yêu cầu trích dẫn công trình IJCNN 2011 khi sử dụng hoặc đề cập GTSRB. | Đã xác minh yêu cầu trích dẫn; **trích dẫn không tự thay thế việc xác minh quyền sử dụng**. |

Một [bản ghi do bên thứ ba lưu](https://github.com/datasets-mila/datasets--gtsrb/blob/master/README.rst) dẫn lại trang benchmark cũ và ghi “The data is free to use”. Đây là **thông tin thứ cấp**, không đủ để tự xác nhận điều khoản gốc hiện hành hoặc quyền phân phối lại. Bản ghi đó cũng nhắc GPLv2 trong ngữ cảnh phần mềm phân tích kết quả, không phải bằng chứng rằng dữ liệu ảnh GTSRB có giấy phép GPLv2.

Đã thử mở [bản lưu trữ lịch sử của trang benchmark](https://web.archive.org/web/20241109133333/https://benchmark.ini.rub.de/gtsrb_dataset.html), nhưng Internet Archive trả về trạng thái **Temporarily Offline** trong lần kiểm tra này; vì vậy chưa đối chiếu được nguyên văn bản gốc lịch sử. Không kết luận rằng tài liệu cấp phép không tồn tại ở nơi khác.

### Thông tin trích dẫn từ nguồn chính thức

J. Stallkamp, M. Schlipsing, J. Salmen và C. Igel, *The German Traffic Sign Recognition Benchmark: A multi-class classification competition*, IEEE International Joint Conference on Neural Networks, trang 1453–1460, 2011. Nguồn: [trang benchmark GTSRB](https://github.com/houbensebastian/GermanTrafficSignBenchmarks).

## 5. Trạng thái các bước tại lần dừng trước

| Công việc | Trạng thái | Lý do |
|---|---|---|
| Xác minh điều khoản sử dụng phù hợp | `NOT COMPLETED` | Chưa xác minh đầy đủ phạm vi quyền và điều kiện áp dụng. |
| Tải, kiểm tra ZIP và giải nén | `NOT COMPLETED` | Điều kiện dừng đang có hiệu lực. |
| Đếm ảnh 43 lớp, kiểm tra ảnh/nhãn | `NOT COMPLETED` | Chưa có dataset local; không tự tạo số liệu. |
| SHA-256 ảnh, trùng lặp, track và leakage | `NOT COMPLETED` | Chưa có ảnh/annotation thực tế để kiểm tra. |
| Chia train/validation/robustness, official test | `NOT COMPLETED` | Chưa kiểm chứng dữ liệu và track ID. |
| Script EDA, biểu đồ, manifest và `reports/DATASET_REPORT.md` | `NOT COMPLETED` | Phải dừng sau bước kiểm tra nguồn; không tạo báo cáo thực nghiệm rỗng thành kết quả giả. |
| Kiểm thử giao diện/model bằng chạy ứng dụng | `NOT COMPLETED` trong Phase 3 | Chỉ kiểm tra hash model và trạng thái tệp; kiểm thử giao diện Phase 1 được mô tả riêng trong [PROJECT_ANALYSIS.md](../PROJECT_ANALYSIS.md). |
| Huấn luyện ML/DL | `NOT COMPLETED — KHÔNG THỰC HIỆN` | Không thuộc Phase 3. |

## 6. Việc đã yêu cầu người dùng tại lần dừng trước

1. Cung cấp đường dẫn tới **điều khoản gốc** hoặc xác nhận bằng văn bản của bên có quyền đối với ba gói final, bao gồm quyền dùng cho đồ án/học tập, trích dẫn, kết quả phái sinh và điều kiện phân phối lại; hoặc chủ động liên hệ người duy trì được liệt kê tại [trang benchmark](https://github.com/houbensebastian/GermanTrafficSignBenchmarks).
2. Với kế hoạch không đăng ảnh gốc lên GitHub, một xác nhận rõ quyền sử dụng học tập **và giới hạn chia sẻ áp dụng** có thể đủ để xem xét bước tiếp theo; không cần mặc định rằng được phép phân phối lại. Quyết định của người dùng tự nó không thay thế bằng chứng về quyền của bên sở hữu.
3. Sau khi có bằng chứng và người dùng xác nhận tiếp tục Phase 3, mới tạo quy tắc `.gitignore` tối thiểu cho `data/raw/gtsrb/`, kiểm tra `git check-ignore`, rồi chuẩn bị dữ liệu nếu điều kiện phù hợp. Tiếp tục giữ test chính thức độc lập và chỉ chia theo track khi xác minh được track ID.

### Mẫu câu hỏi tới người duy trì — chưa gửi

> We are preparing a university traffic-sign recognition project. May we download and use the official GTSRB final training images, final test images and final test ground truth for non-commercial academic analysis, model training and evaluation? We do not plan to redistribute the original images. Please provide the authoritative terms, required attribution, and any restrictions on including sample images, aggregate results, derived manifests or trained model weights in a thesis or public repository.

## 7. Bàn giao và kiểm thử tại lần dừng trước

- **File tạo:** [DATA_SOURCE_REVIEW.md](./DATA_SOURCE_REVIEW.md).
- **File hiện có sửa/xóa:** không có; không commit hoặc push.
- **Đã chạy:** `git status`, kiểm tra branch/remote, kiểm kê cấu hình, kiểm tra sự hiện diện `.gitignore` và dữ liệu, tính SHA-256 hai model; xem metadata các trang nguồn nêu trên.
- **Không chạy:** kiểm thử dữ liệu, `git check-ignore`, EDA, chia tập, huấn luyện hoặc chạy lại giao diện. Không có số liệu dataset thực nghiệm.

**Điểm dừng trước đây:** chờ bằng chứng và quyết định của người dùng. Người dùng đã cung cấp trích dẫn và xác nhận phạm vi tiếp tục như mục 0; chưa chuyển sang Phase 4.

## 8. Cập nhật thực thi sau khi người dùng xác nhận (18/12/2026)

Sau khi người dùng xác nhận phạm vi sử dụng ở mục 0, các bước kỹ thuật của Phase 3 đã được thực thi trên máy local:

- Đã tải đủ 3 gói chính thức và xác thực CRC + SHA-256 trong `data/manifests/gtsrb_archives.json`.
- Đã giải nén vào `data/raw/gtsrb/` và giữ nguyên dữ liệu gốc.
- Đã chạy kiểm tra cấu trúc/nhãn/ảnh lỗi/trùng lặp/track/split qua các script mới trong `scripts/`.
- Đã tạo báo cáo thực nghiệm tại `reports/DATASET_REPORT.md` và các manifest trong `data/manifests/`.

Lưu ý: các mục "NOT COMPLETED" ở phần 5 phản ánh **trạng thái tại lần dừng trước khi có xác nhận**; trạng thái mới nhất phải xem trong `reports/DATASET_REPORT.md` và các manifest tương ứng.
