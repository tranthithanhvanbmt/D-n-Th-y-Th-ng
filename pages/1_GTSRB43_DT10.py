"""Multipage Streamlit interface for the isolated GTSRB43 DT10 namespace."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gtsrb43.image_processing import decode_uploaded_image, simulate_image_condition
from src.gtsrb43.model_loader import load_class_mapping, load_runtime
from src.gtsrb43.predictor import PredictionResult, predict_with_runtime
from src.gtsrb43.traffic_law import (
    UNVERIFIED_LEGAL_NOTICE_VI,
    format_sign_law_view,
    load_local_reference_image,
)


MODEL_CHOICES = {
    "Deep CNN — mặc định (validation tốt nhất)": "deep_cnn",
    "HOG + LinearSVC": "hog_svm",
    "MobileNetV2 — mô hình thử nghiệm": "mobilenetv2",
}
MODEL_DETAILS = {
    "deep_cnn": {
        "name": "Deep CNN",
        "accuracy": "98.6715%",
        "f1": "98.2005%",
        "note": "Validation tốt nhất hiện tại. Phase 5.1 ghi nhận caveat RandomContrast trong checkpoint khi training; inference không bật augmentation và metric đã được tái lập.",
    },
    "hog_svm": {
        "name": "HOG + LinearSVC",
        "accuracy": "92.0290%",
        "f1": "90.8060%",
        "note": "Điểm decision score dùng xếp hạng; không phải xác suất và không hiển thị confidence.",
    },
    "mobilenetv2": {
        "name": "MobileNetV2 Transfer Learning",
        "accuracy": "53.9130%",
        "f1": "44.8877%",
        "note": "Mô hình thử nghiệm; validation thấp hơn Phase 4 và Phase 5, không nên xem là mô hình thay thế.",
    },
}
RESULT_KEY = "gtsrb43_prediction_result"


def _model_selector(key: str) -> str:
    display_name = st.selectbox("Chọn mô hình GTSRB43", list(MODEL_CHOICES), index=0, key=key)
    model_id = MODEL_CHOICES[display_name]
    st.caption(f"Đang chọn: {MODEL_DETAILS[model_id]['name']} — namespace `gtsrb43`, 43 lớp (class_id 0–42).")
    return model_id


def _class_record(mapping: dict[int, dict[str, Any]], class_id: int) -> dict[str, Any]:
    return mapping.get(
        class_id,
        {
            "class_id": class_id,
            "english_name": None,
            "vietnamese_name": None,
            "description_vi": None,
            "sign_group": None,
            "safety_warning_vi": None,
            "legal_basis_vi": None,
            "legal_basis_status": "Chưa có dữ liệu ánh xạ cho lớp này.",
        },
    )


def _prediction_rows(result: PredictionResult, mapping: dict[int, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for rank, item in enumerate(result.top3, start=1):
        record = _class_record(mapping, item.class_id)
        if result.score_type == "softmax_probability":
            score_text = f"{item.score:.2%}"
        else:
            score_text = f"{item.score:.6f} (decision score; không phải xác suất)"
        rows.append(
            {
                "Hạng": rank,
                "Mã lớp": item.class_id,
                "Tên biển (VI)": record.get("vietnamese_name") or f"Chưa có dữ liệu cho lớp {item.class_id}",
                "Điểm": score_text,
            }
        )
    return pd.DataFrame(rows)


def _render_prediction(
    result: PredictionResult,
    mapping: dict[int, dict[str, Any]],
    image: Image.Image,
    caption: str,
) -> None:
    record = _class_record(mapping, result.class_id)
    view = format_sign_law_view(record)
    vietnamese_name = view.get("vietnamese_name")
    if vietnamese_name:
        st.success(f"Dự đoán: {vietnamese_name}")
        if view.get("original_name"):
            st.caption(f"Tên gốc GTSRB43: `{view['original_name']}` (class_id `{result.class_id}`)")
    else:
        st.warning(f"Chưa có dữ liệu tên/ý nghĩa cho GTSRB43 class_id {result.class_id}.")

    image_col, detail_col = st.columns([1, 1.4], vertical_alignment="top")
    with image_col:
        st.image(image, caption=caption, use_container_width=True)
        ref_image = load_local_reference_image(result.class_id)
        if ref_image is not None:
            st.image(
                ref_image,
                caption=f"Ảnh mẫu minh họa lớp GTSRB {result.class_id} (tập train cục bộ, chỉ để đối chiếu)",
                use_container_width=True,
            )
    with detail_col:
        st.metric("Mã lớp GTSRB43", result.class_id)
        if result.score_type == "softmax_probability" and result.confidence is not None:
            st.metric("Độ tin cậy softmax", f"{result.confidence:.2%}")
        elif result.score_type == "decision_score":
            st.info("HOG-SVM không cung cấp xác suất hiệu chỉnh; không hiển thị confidence.")
        st.caption(f"Mô hình: {MODEL_DETAILS[result.model_id]['name']}")
        st.caption(f"Thời gian nhận diện (tiền xử lý + mô hình): {result.elapsed_seconds * 1000:.1f} ms")
        st.subheader("Top 3 dự đoán")
        st.dataframe(_prediction_rows(result, mapping), hide_index=True, use_container_width=True)

    st.subheader("Ý nghĩa biển báo và hướng dẫn tuân thủ")
    if view.get("description_vi"):
        st.markdown(f"**Ý nghĩa:** {view['description_vi']}")
        if view.get("category"):
            st.caption(f"Nhóm biển báo: {view['category']}")
        if view.get("driver_action_vi"):
            st.info(f"**Người tham gia giao thông cần làm gì:** {view['driver_action_vi']}")
        if view.get("prohibition_vi"):
            st.warning(f"**Hành vi bị cấm / hạn chế:** {view['prohibition_vi']}")
        if view.get("scope_vi"):
            st.markdown(f"**Phạm vi áp dụng:** {view['scope_vi']}")
    else:
        st.info("Chưa có dữ liệu mô tả ý nghĩa cho lớp này; không suy diễn nội dung.")

    st.subheader("Đối chiếu hệ thống biển báo & Pháp luật Việt Nam")
    st.markdown(f"**Tình trạng tương đương:** {view['equivalence_label_vi']}")
    if view["is_verified"]:
        st.markdown(f"**Mã biển báo Việt Nam (đã xác minh):** `{view['vietnamese_sign_code']}`")
        if view.get("vietnamese_equivalence"):
            st.markdown(f"**Biển báo tương ứng tại Việt Nam:** {view['vietnamese_equivalence']}")
        if view["equivalence_level"] == "partial" and view.get("equivalence_comparison_vi"):
            st.warning(f"**Lưu ý tương đương một phần:** {view['equivalence_comparison_vi']}")
        st.markdown(f"**Căn cứ pháp luật Việt Nam:** {view['legal_basis_vi']}")

        with st.expander("Văn bản pháp luật nguồn & liên kết kiểm chứng", expanded=True):
            for doc in view["legal_documents"]:
                article_parts = [p for p in (doc.get("article"), doc.get("clause"), doc.get("point")) if p]
                article_text = " · ".join(article_parts) if article_parts else "Theo quy định chung của văn bản"
                st.markdown(
                    f"- **{doc['document_name']}** (`{doc['document_number']}`) — {doc['issuing_authority']}  \n"
                    f"  Điều/Khoản/Mục: {article_text}  \n"
                    f"  Hiệu lực từ: `{doc['effective_date']}` · Tình trạng: {doc['validity_status']}  \n"
                    f"  [Mở nguồn chính thức]({doc['official_url']})"
                )
            if view["source_urls"]:
                links = " · ".join(f"[{url}]({url})" for url in view["source_urls"])
                st.caption(f"Nguồn tra cứu chính thức: {links}")
    else:
        st.warning(view.get("unverified_notice_vi") or UNVERIFIED_LEGAL_NOTICE_VI)

    if view.get("sanction_note_vi"):
        st.caption(f"**Phân biệt ý nghĩa và xử phạt:** {view['sanction_note_vi']}")
    if view.get("notes"):
        st.caption(f"**Ghi chú đối chiếu:** {view['notes']}")
    if view.get("last_verified_date"):
        st.caption(f"Ngày kiểm tra thông tin pháp luật: `{view['last_verified_date']}`")


def _run_prediction(model_id: str, image: Image.Image, image_key: str, mapping: dict[int, dict[str, Any]]) -> None:
    try:
        with st.spinner(f"Đang nạp {MODEL_DETAILS[model_id]['name']} và nhận diện ảnh…"):
            runtime = load_runtime(model_id)
            result = predict_with_runtime(model_id, runtime, image)
        st.session_state[RESULT_KEY] = {
            "model_id": model_id,
            "image_key": image_key,
            "result": result,
        }
    except FileNotFoundError as exc:
        st.error(f"Không tìm thấy checkpoint hoặc metadata: {exc}")
    except (ValueError, TypeError) as exc:
        st.error(f"Không thể nhận diện do dữ liệu hoặc cấu hình mô hình không hợp lệ: {exc}")
    except Exception as exc:  # backend errors should be surfaced in Vietnamese, not crash the page
        st.error(f"Mô hình chưa thể chạy. Chi tiết kỹ thuật: {type(exc).__name__}: {exc}")


def _upload_image(key: str) -> tuple[Image.Image | None, str | None, str | None]:
    uploaded = st.file_uploader(
        "Tải ảnh biển báo lên (JPG, JPEG hoặc PNG)",
        type=["jpg", "jpeg", "png"],
        key=key,
        help="Nên chọn một ảnh cắt có một biển báo rõ; ứng dụng chưa định vị biển trong toàn cảnh.",
    )
    st.caption("Giới hạn của ứng dụng: 15 MB mỗi ảnh. Chỉ nhận ảnh JPG, JPEG hoặc PNG hợp lệ.")
    if uploaded is None:
        st.info("Chọn một ảnh JPG, JPEG hoặc PNG để bắt đầu.")
        return None, None, None
    payload = uploaded.getvalue()
    image_key = hashlib.sha256(payload).hexdigest()
    try:
        image = decode_uploaded_image(payload, uploaded.name)
    except ValueError as exc:
        st.error(str(exc))
        return None, None, None
    return image, uploaded.name, image_key


def render_introduction() -> None:
    st.header("Nhận diện biển báo giao thông — GTSRB43")
    st.write(
        "Bản demo học thuật nhận diện một biển báo trong ảnh và trả về class_id thuộc namespace riêng GTSRB43 (0–42). "
        "Đây là phân loại ảnh, không phải phát hiện vị trí biển trong toàn cảnh."
    )
    st.info("Legacy58 vẫn là trang ứng dụng gốc; nhãn và mô hình Legacy58 không được dùng cho GTSRB43.")

    columns = st.columns(3)
    for column, model_id in zip(columns, ("deep_cnn", "hog_svm", "mobilenetv2")):
        details = MODEL_DETAILS[model_id]
        with column:
            st.subheader(details["name"])
            st.metric("Độ chính xác Validation", details["accuracy"])
            st.metric("F1-macro (Validation)", details["f1"])
            st.caption(details["note"])

    st.subheader("Cách sử dụng")
    st.markdown(
        "1. Mở **Nhận diện** và tải ảnh cắt một biển báo.\n"
        "2. Chọn một trong ba mô hình; Deep CNN được chọn mặc định vì validation tốt nhất.\n"
        "3. Bấm **Nhận diện biển báo** để xem tên mô tả, mã lớp, top 3 và thời gian xử lý."
    )
    st.caption(
        "Ánh xạ biển báo Việt Nam dựa trên QCVN 41:2024/BGTVT (Thông tư 51/2024/TT-BGTVT) và Luật 36/2024/QH15 (kiểm tra ngày 2026-12-19); "
        "phân biệt rõ tương đương trực tiếp, tương đương một phần và chưa xác minh. Không tự suy ra mức phạt từ ảnh."
    )
    st.subheader("Nhóm phát triển")
    st.markdown(
        "**Nhóm 3 — Dự án DT10:**\n"
        "- Nguyễn Hùng Ái\n"
        "- Đỗ Lâm Nhật Bình\n"
        "- Trương Kỳ Gia Bảo"
    )


def render_recognition(mapping: dict[int, dict[str, Any]]) -> None:
    st.header("Nhận diện biển báo")
    model_id = _model_selector("gtsrb43_recognition_model")
    version_key = "gtsrb43_recognition_upload_version"
    st.session_state.setdefault(version_key, 0)
    upload_key = f"gtsrb43_recognition_upload_{st.session_state[version_key]}"
    image, filename, image_digest = _upload_image(upload_key)

    reset_col, action_col = st.columns([1, 3])
    with reset_col:
        if st.button("Xóa ảnh / làm lại", key="gtsrb43_recognition_reset"):
            st.session_state[version_key] += 1
            st.session_state.pop(RESULT_KEY, None)
            st.rerun()
    if image is None or filename is None or image_digest is None:
        return
    with action_col:
        st.caption(f"Ảnh: {filename} · RGB · {image.width}×{image.height} px")
    st.image(image, caption="Ảnh gốc — không bị chỉnh sửa", use_container_width=True)

    if st.button("Nhận diện biển báo", type="primary", key="gtsrb43_recognize"):
        _run_prediction(model_id, image, image_digest, mapping)
    saved = st.session_state.get(RESULT_KEY)
    if saved and saved.get("model_id") == model_id and saved.get("image_key") == image_digest:
        _render_prediction(saved["result"], mapping, image, "Ảnh đầu vào")


def render_condition_demo(mapping: dict[int, dict[str, Any]]) -> None:
    st.header("Thử nghiệm điều kiện ảnh")
    st.warning(
        "Đây là mô phỏng trên ảnh người dùng trong bộ nhớ, không phải đánh giá robustness chính thức Phase 8. "
        "Ảnh gốc không bị ghi đè và ảnh biến đổi không dùng để huấn luyện/tinh chỉnh."
    )
    model_id = _model_selector("gtsrb43_condition_model")
    version_key = "gtsrb43_condition_upload_version"
    st.session_state.setdefault(version_key, 0)
    upload_key = f"gtsrb43_condition_upload_{st.session_state[version_key]}"
    original, filename, image_digest = _upload_image(upload_key)
    if original is None or filename is None or image_digest is None:
        if st.button("Xóa ảnh / làm lại", key="gtsrb43_condition_reset_empty"):
            st.session_state[version_key] += 1
            st.rerun()
        return

    condition_display = st.selectbox("Chọn điều kiện mô phỏng", ["Ảnh bị mờ (Blur)", "Thiếu sáng (Low Light)", "Nhiễu (Noise)"])
    condition_key = {
        "Ảnh bị mờ (Blur)": "blur",
        "Thiếu sáng (Low Light)": "low_light",
        "Nhiễu (Noise)": "noise",
    }[condition_display]
    intensity = st.slider("Cường độ mô phỏng", min_value=0.0, max_value=1.0, value=0.45, step=0.05)
    simulated = simulate_image_condition(original, condition_key, intensity)
    before, after = st.columns(2)
    with before:
        st.image(original, caption="Ảnh gốc (giữ nguyên)", use_container_width=True)
    with after:
        st.image(simulated, caption=f"Ảnh mô phỏng: {condition_display}", use_container_width=True)
    st.caption("Ảnh mô phỏng được tạo thành bản mới trong bộ nhớ; không ghi đè hoặc lưu ảnh gốc.")

    if st.button("Nhận diện ảnh mô phỏng", type="primary", key="gtsrb43_condition_predict"):
        _run_prediction(model_id, simulated, f"{image_digest}:{condition_key}:{intensity}", mapping)
    saved = st.session_state.get(RESULT_KEY)
    expected_key = f"{image_digest}:{condition_key}:{intensity}"
    if saved and saved.get("model_id") == model_id and saved.get("image_key") == expected_key:
        _render_prediction(saved["result"], mapping, simulated, f"Ảnh mô phỏng: {condition_display}")

    if st.button("Xóa ảnh mô phỏng / làm lại", key="gtsrb43_condition_reset"):
        st.session_state[version_key] += 1
        st.session_state.pop(RESULT_KEY, None)
        st.rerun()


def main() -> None:
    st.title("🚦 DT10 — Nhận diện biển báo GTSRB43")
    st.caption("Trang GTSRB43 tách biệt với ứng dụng Legacy58. Không dùng labels.csv hoặc mô hình 58 lớp cho kết quả ở đây.")
    try:
        mapping = load_class_mapping()
    except Exception as exc:
        st.error(f"Không nạp được mapping GTSRB43: {exc}")
        return

    page = st.sidebar.radio("Khu vực", ["Giới thiệu", "Nhận diện", "Thử nghiệm điều kiện ảnh"], index=0)
    if page == "Giới thiệu":
        render_introduction()
    elif page == "Nhận diện":
        render_recognition(mapping)
    else:
        render_condition_demo(mapping)

    st.divider()
    st.caption("Kết quả chỉ mang tính tham khảo; người điều khiển cần quan sát và tuân thủ biển báo thực tế.")


if __name__ == "__main__":
    main()
