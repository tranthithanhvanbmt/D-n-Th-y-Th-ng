# D-n-Th-y-Th-ng

## Hệ thống Nhận diện Biển báo Giao thông & Cảnh báo Luật (DT10)

Dự án **DT10** hoàn chỉnh từ Phase 3 đến Phase 10, tích hợp nhận diện 43 lớp biển báo **GTSRB43** (tách biệt hoàn toàn với hệ thống **Legacy58** gốc) cùng mô phỏng suy giảm chất lượng ảnh (Blur / Low Light / Noise) và tra cứu ánh xạ pháp luật giao thông Việt Nam có kiểm chứng.

- **Mô hình GTSRB43:** Deep CNN (mặc định, Official Test `97.09%` Accuracy / `95.67%` F1-macro), HOG + LinearSVC (`92.86%` / `92.18%`), MobileNetV2 — Thử nghiệm (`58.22%` / `47.41%`).
- **Báo cáo tổng kết & bàn giao:** [PHASE10_FINAL_EVALUATION_REPORT.md](./PHASE10_FINAL_EVALUATION_REPORT.md) · [FINAL_HANDOVER_CHECKLIST.md](./FINAL_HANDOVER_CHECKLIST.md) · [PHASE9_VIETNAM_TRAFFIC_LAW_REPORT.md](./PHASE9_VIETNAM_TRAFFIC_LAW_REPORT.md) · [PHASE8_ROBUSTNESS_REPORT.md](./PHASE8_ROBUSTNESS_REPORT.md).
- **Chạy ứng dụng Streamlit:** `streamlit run app.py` (bao gồm trang gốc Legacy58 và trang đa mô hình `pages/1_GTSRB43_DT10.py`).
- **Chạy bộ kiểm thử (46 tests, Phase 3–10):** `python -m unittest discover -s tests -p "test_*.py" -v`.

---

# Traffic Sign Recognition App

A Streamlit web application that classifies uploaded traffic sign images using a trained Keras model.

## Overview

This project demonstrates how a machine learning model can be integrated into a simple web application. Users upload an image of a traffic sign, and the app predicts the most likely traffic sign class using a pre-trained model.

The goal of this project is to practice model deployment, Streamlit app development, and basic machine learning application structure.

## Features

- Upload a traffic sign image
- Run prediction using a trained Keras model
- Display the predicted class
- Use a CSV file for class-label mapping
- Run locally or deploy on Streamlit Community Cloud

## Tech Stack

- **Python**
- **Streamlit**
- **TensorFlow / Keras**
- **Pandas**
- **CSV label mapping**

## Project Structure

```text
traffic-sign-recognition-app/
├── app.py
├── traffic_sign_model.keras
├── labels.csv
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

Make sure you have Python installed.

```bash
python --version
```

### Installation

```bash
git clone https://github.com/Al-Farhan-Seg/traffic-sign-recognition-app.git
cd traffic-sign-recognition-app
pip install -r requirements.txt
```

### Run Locally

```bash
streamlit run app.py
```

## Deployment

This app can be deployed on Streamlit Community Cloud.

1. Push the project to GitHub.
2. Go to Streamlit Community Cloud.
3. Create a new app from the GitHub repository.
4. Set `app.py` as the entry point.
5. Select Python 3.11 if TensorFlow dependency issues appear.
6. Deploy the app.

## What I Learned

- How to connect a trained machine learning model to a web interface
- How to use Streamlit for quick ML app deployment
- How to structure files for a small ML project
- How class-label mappings work in image classification apps

## Future Improvements

- [ ] Add confidence scores
- [ ] Improve the UI design
- [ ] Add sample test images
- [ ] Add error handling for invalid uploads
- [ ] Deploy a live version and link it here

## Author

Built by [Farhan Segujja](https://github.com/Al-Farhan-Seg).

## DT10 — GTSRB data and citation

The original app and its 58-class model remain separate from the GTSRB 43-class dataset used for DT10 data analysis. Raw GTSRB images are kept locally under `data/raw/gtsrb/` and are not redistributed or committed to Git. The local sample-image grid is also excluded from Git.

Dataset source: [GTSRB benchmark](https://benchmark.ini.rub.de/gtsrb_dataset.html) and its [official archive](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html). The source statement supplied by the user, its verification limits, and the unconfirmed redistribution rights are documented in [DATA_SOURCE_REVIEW.md](./reports/DATA_SOURCE_REVIEW.md). No named license is assigned to the images.

Please cite: Johannes Stallkamp, Marc Schlipsing, Jan Salmen, and Christian Igel. “The German Traffic Sign Recognition Benchmark: A multi-class classification competition.” *IEEE International Joint Conference on Neural Networks*, pp. 1453–1460, 2011.
