"""Validation, summarization, and display helpers for the GTSRB43 -> Vietnam traffic law mapping (Phase 9)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LABELS_PATH = PROJECT_ROOT / "data" / "gtsrb43" / "vietnamese_labels.json"
LOCAL_TRAIN_IMAGES_DIR = PROJECT_ROOT / "data" / "raw" / "gtsrb" / "GTSRB_Final_Training_Images"

EXPECTED_CLASS_IDS = tuple(range(43))
VALID_EQUIVALENCE_LEVELS = {"direct", "partial", "unverified"}
VALID_VERIFICATION_STATUSES = {"verified_direct", "verified_partial", "unverified"}
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

UNVERIFIED_LEGAL_NOTICE_VI = (
    "Chưa xác minh được căn cứ hoặc biển báo tương đương trong hệ thống pháp luật Việt Nam. "
    "Thông tin này chỉ nhằm giải thích ý nghĩa biển báo trong bộ dữ liệu GTSRB."
)

EQUIVALENCE_LABELS_VI = {
    "direct": "Tương đương trực tiếp với biển báo Việt Nam",
    "partial": "Tương đương một phần (có điểm khác biệt về phạm vi/quy cách)",
    "unverified": "Chưa xác minh tương đương tại Việt Nam",
}

REQUIRED_ENTRY_FIELDS = (
    "class_id",
    "original_name",
    "vietnamese_name",
    "category",
    "description_vi",
    "driver_action_vi",
    "prohibition_vi",
    "scope_vi",
    "vietnamese_equivalence",
    "vietnamese_sign_code",
    "equivalence_level",
    "legal_basis_vi",
    "legal_documents",
    "source_urls",
    "verification_status",
    "last_verified_date",
    "notes",
)

REQUIRED_LEGAL_DOC_FIELDS = (
    "document_name",
    "document_number",
    "issuing_authority",
    "article",
    "clause",
    "point",
    "effective_date",
    "validity_status",
    "official_url",
)


def is_valid_http_url(url: Any) -> bool:
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def load_law_mapping_payload(path: Path | None = None) -> dict[str, Any]:
    target = (path or LABELS_PATH).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu nhãn/luật GTSRB43: {target}")
    return json.loads(target.read_text(encoding="utf-8"))


def validate_law_mapping_payload(payload: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Validate structural completeness, URL format, and anti-fabrication rules for all 43 classes."""

    if payload.get("dataset_id") != "gtsrb43":
        raise ValueError("Mapping phải thuộc namespace dataset_id='gtsrb43'.")

    classes = payload.get("classes")
    if not isinstance(classes, list) or len(classes) != 43:
        raise ValueError(f"Mapping phải có đúng 43 lớp; nhận được {len(classes) if isinstance(classes, list) else type(classes)}.")

    mapping: dict[int, dict[str, Any]] = {}
    for entry in classes:
        if not isinstance(entry, dict):
            raise ValueError("Mỗi phần tử trong 'classes' phải là một dict.")

        missing_keys = [k for k in REQUIRED_ENTRY_FIELDS if k not in entry]
        if missing_keys:
            raise ValueError(f"class_id={entry.get('class_id')} thiếu các trường bắt buộc: {missing_keys}")

        cid = int(entry["class_id"])
        if cid in mapping or cid not in EXPECTED_CLASS_IDS:
            raise ValueError(f"class_id không hợp lệ hoặc bị trùng: {cid}")

        for non_empty_str in ("original_name", "vietnamese_name", "category", "description_vi", "driver_action_vi", "scope_vi", "notes"):
            val = entry.get(non_empty_str)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"class_id={cid} có trường '{non_empty_str}' rỗng hoặc không hợp lệ.")

        if not DATE_PATTERN.match(str(entry.get("last_verified_date", ""))):
            raise ValueError(f"class_id={cid} có last_verified_date không đúng định dạng YYYY-MM-DD.")

        eq_level = entry.get("equivalence_level")
        ver_status = entry.get("verification_status")
        if eq_level not in VALID_EQUIVALENCE_LEVELS:
            raise ValueError(f"class_id={cid} có equivalence_level không hợp lệ: {eq_level}")
        if ver_status not in VALID_VERIFICATION_STATUSES:
            raise ValueError(f"class_id={cid} có verification_status không hợp lệ: {ver_status}")

        docs = entry.get("legal_documents")
        urls = entry.get("source_urls")
        if not isinstance(docs, list) or not isinstance(urls, list):
            raise ValueError(f"class_id={cid}: legal_documents và source_urls phải là list.")

        for url in urls:
            if not is_valid_http_url(url):
                raise ValueError(f"class_id={cid}: URL nguồn không hợp lệ: {url!r}")

        if eq_level == "unverified":
            if ver_status != "unverified":
                raise ValueError(f"class_id={cid}: lớp unverified phải có verification_status='unverified'.")
            if entry.get("vietnamese_sign_code") is not None:
                raise ValueError(f"class_id={cid}: lớp unverified không được tự gán vietnamese_sign_code.")
            if entry.get("vietnamese_equivalence") is not None:
                raise ValueError(f"class_id={cid}: lớp unverified không được gán vietnamese_equivalence.")
            if entry.get("legal_basis_vi") is not None:
                raise ValueError(f"class_id={cid}: lớp unverified phải để legal_basis_vi=None.")
            if docs:
                raise ValueError(f"class_id={cid}: lớp unverified không được gán legal_documents.")
        else:
            expected_status = "verified_direct" if eq_level == "direct" else "verified_partial"
            if ver_status != expected_status:
                raise ValueError(f"class_id={cid}: verification_status={ver_status} không khớp equivalence_level={eq_level}.")
            if not isinstance(entry.get("vietnamese_sign_code"), str) or not entry["vietnamese_sign_code"].strip():
                raise ValueError(f"class_id={cid}: lớp {eq_level} phải có vietnamese_sign_code đã xác minh.")
            if not isinstance(entry.get("vietnamese_equivalence"), str) or not entry["vietnamese_equivalence"].strip():
                raise ValueError(f"class_id={cid}: lớp {eq_level} phải có vietnamese_equivalence.")
            if not isinstance(entry.get("legal_basis_vi"), str) or not entry["legal_basis_vi"].strip():
                raise ValueError(f"class_id={cid}: lớp {eq_level} phải có legal_basis_vi.")
            if not docs or not urls:
                raise ValueError(f"class_id={cid}: lớp {eq_level} phải có legal_documents và source_urls.")
            if eq_level == "partial":
                comp = entry.get("equivalence_comparison_vi")
                if not isinstance(comp, str) or not comp.strip():
                    raise ValueError(f"class_id={cid}: lớp partial phải nêu rõ điểm giống/khác và giới hạn ánh xạ.")

            for doc in docs:
                if not isinstance(doc, dict):
                    raise ValueError(f"class_id={cid}: phần tử legal_documents phải là dict.")
                missing_doc_keys = [k for k in REQUIRED_LEGAL_DOC_FIELDS if k not in doc]
                if missing_doc_keys:
                    raise ValueError(f"class_id={cid}: legal_document thiếu trường: {missing_doc_keys}")
                for req_str in ("document_name", "document_number", "issuing_authority", "validity_status"):
                    if not isinstance(doc.get(req_str), str) or not doc[req_str].strip():
                        raise ValueError(f"class_id={cid}: legal_document có '{req_str}' rỗng.")
                if not DATE_PATTERN.match(str(doc.get("effective_date", ""))):
                    raise ValueError(f"class_id={cid}: effective_date không hợp lệ: {doc.get('effective_date')!r}")
                if not is_valid_http_url(doc.get("official_url")):
                    raise ValueError(f"class_id={cid}: official_url không hợp lệ: {doc.get('official_url')!r}")

        mapping[cid] = entry

    if tuple(sorted(mapping)) != EXPECTED_CLASS_IDS:
        raise ValueError("Mapping không bao phủ đầy đủ class_id 0..42.")
    return mapping


def summarize_equivalence_counts(mapping: dict[int, dict[str, Any]]) -> dict[str, int]:
    counts = {"direct": 0, "partial": 0, "unverified": 0}
    for cid in EXPECTED_CLASS_IDS:
        level = str(mapping[cid].get("equivalence_level", "unverified"))
        if level in counts:
            counts[level] += 1
    return counts


def format_sign_law_view(record: dict[str, Any]) -> dict[str, Any]:
    """Build a safe, UI-ready view dictionary ensuring unverified entries never appear official."""

    eq_level = str(record.get("equivalence_level") or "unverified")
    is_verified = eq_level in {"direct", "partial"} and bool(record.get("legal_basis_vi")) and bool(record.get("legal_documents"))

    if not is_verified:
        return {
            "class_id": record.get("class_id"),
            "original_name": record.get("original_name") or record.get("english_name"),
            "vietnamese_name": record.get("vietnamese_name"),
            "category": record.get("category") or record.get("sign_group"),
            "description_vi": record.get("description_vi"),
            "driver_action_vi": record.get("driver_action_vi") or record.get("safety_warning_vi"),
            "prohibition_vi": record.get("prohibition_vi"),
            "scope_vi": record.get("scope_vi"),
            "equivalence_level": "unverified",
            "equivalence_label_vi": EQUIVALENCE_LABELS_VI["unverified"],
            "vietnamese_equivalence": None,
            "vietnamese_sign_code": None,
            "equivalence_comparison_vi": None,
            "is_verified": False,
            "legal_basis_vi": None,
            "unverified_notice_vi": UNVERIFIED_LEGAL_NOTICE_VI,
            "legal_documents": [],
            "source_urls": [],
            "sanction_note_vi": record.get("sanction_note_vi") or UNVERIFIED_LEGAL_NOTICE_VI,
            "last_verified_date": record.get("last_verified_date"),
            "notes": record.get("notes"),
        }

    return {
        "class_id": record.get("class_id"),
        "original_name": record.get("original_name") or record.get("english_name"),
        "vietnamese_name": record.get("vietnamese_name"),
        "category": record.get("category") or record.get("sign_group"),
        "description_vi": record.get("description_vi"),
        "driver_action_vi": record.get("driver_action_vi") or record.get("safety_warning_vi"),
        "prohibition_vi": record.get("prohibition_vi"),
        "scope_vi": record.get("scope_vi"),
        "equivalence_level": eq_level,
        "equivalence_label_vi": EQUIVALENCE_LABELS_VI[eq_level],
        "vietnamese_equivalence": record.get("vietnamese_equivalence"),
        "vietnamese_sign_code": record.get("vietnamese_sign_code"),
        "equivalence_comparison_vi": record.get("equivalence_comparison_vi"),
        "is_verified": True,
        "legal_basis_vi": record.get("legal_basis_vi"),
        "unverified_notice_vi": None,
        "legal_documents": list(record.get("legal_documents") or []),
        "source_urls": list(record.get("source_urls") or []),
        "sanction_note_vi": record.get("sanction_note_vi"),
        "last_verified_date": record.get("last_verified_date"),
        "notes": record.get("notes"),
    }


def load_local_reference_image(class_id: int, train_dir: Path | None = None) -> Image.Image | None:
    """Optionally load one local training example image (read-only, never official test) for UI illustration."""

    if class_id not in EXPECTED_CLASS_IDS:
        return None
    root = train_dir or LOCAL_TRAIN_IMAGES_DIR
    class_folder = root / f"{int(class_id):05d}"
    if not class_folder.is_dir():
        return None
    candidates = sorted(class_folder.glob("*.ppm"))
    if not candidates:
        return None
    # Pick a high-resolution frame (largest file size among first 30 files) for clean visual clarity
    sample_path = max(candidates[:30], key=lambda p: p.stat().st_size)
    try:
        with Image.open(sample_path) as img:
            return img.convert("RGB").copy()
    except OSError:
        return None
