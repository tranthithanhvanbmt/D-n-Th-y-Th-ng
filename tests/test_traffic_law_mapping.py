"""Unit and integration tests for Phase 9 Vietnam Traffic Law mapping (DT10 GTSRB43)."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

from src.gtsrb43.model_loader import load_class_mapping, load_deep_cnn, load_hog_svm
from src.gtsrb43.predictor import predict_deep_cnn, predict_hog_svm
from src.gtsrb43.traffic_law import (
    EXPECTED_CLASS_IDS,
    LABELS_PATH,
    PROJECT_ROOT,
    REQUIRED_ENTRY_FIELDS,
    REQUIRED_LEGAL_DOC_FIELDS,
    UNVERIFIED_LEGAL_NOTICE_VI,
    format_sign_law_view,
    is_valid_http_url,
    load_law_mapping_payload,
    load_local_reference_image,
    summarize_equivalence_counts,
    validate_law_mapping_payload,
)


class VietnamTrafficLawMappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = load_law_mapping_payload(LABELS_PATH)
        cls.mapping = validate_law_mapping_payload(cls.payload)

    def test_json_is_valid_and_covers_all_43_unique_classes(self):
        raw_text = LABELS_PATH.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
        self.assertEqual(parsed["dataset_id"], "gtsrb43")
        classes = parsed["classes"]
        self.assertEqual(len(classes), 43)
        ids = [int(c["class_id"]) for c in classes]
        self.assertEqual(len(set(ids)), 43)
        self.assertEqual(tuple(sorted(ids)), EXPECTED_CLASS_IDS)

    def test_all_required_fields_and_url_formats_present(self):
        for cid in EXPECTED_CLASS_IDS:
            entry = self.mapping[cid]
            for field in REQUIRED_ENTRY_FIELDS:
                self.assertIn(field, entry, f"class_id={cid} missing {field}")
            for url in entry["source_urls"]:
                self.assertTrue(is_valid_http_url(url), f"Invalid source URL on class {cid}: {url}")
            for doc in entry["legal_documents"]:
                for doc_field in REQUIRED_LEGAL_DOC_FIELDS:
                    self.assertIn(doc_field, doc, f"class_id={cid} doc missing {doc_field}")
                self.assertTrue(is_valid_http_url(doc["official_url"]))
                self.assertTrue(bool(doc["validity_status"].strip()))
                self.assertRegex(doc["effective_date"], r"^\d{4}-\d{2}-\d{2}$")

    def test_equivalence_distribution_and_partial_comparisons(self):
        counts = summarize_equivalence_counts(self.mapping)
        self.assertEqual(sum(counts.values()), 43)
        self.assertEqual(counts["direct"], 36)
        self.assertEqual(counts["partial"], 6)
        self.assertEqual(counts["unverified"], 1)

        for cid, entry in self.mapping.items():
            if entry["equivalence_level"] == "partial":
                comp = entry.get("equivalence_comparison_vi") or ""
                self.assertIn("Điểm giống", comp, f"class_id={cid} partial missing similarity")
                self.assertIn("Điểm khác", comp, f"class_id={cid} partial missing difference")
                self.assertIn("Giới hạn", comp, f"class_id={cid} partial missing limit")

    def test_unverified_class_never_displays_official_legal_basis_or_fines(self):
        entry = self.mapping[30]
        self.assertEqual(entry["original_name"], "Beware of ice/snow")
        self.assertEqual(entry["equivalence_level"], "unverified")
        self.assertEqual(entry["verification_status"], "unverified")
        self.assertIsNone(entry["vietnamese_sign_code"])
        self.assertIsNone(entry["vietnamese_equivalence"])
        self.assertIsNone(entry["legal_basis_vi"])
        self.assertEqual(entry["legal_documents"], [])
        self.assertEqual(entry["source_urls"], [])

        view = format_sign_law_view(entry)
        self.assertFalse(view["is_verified"])
        self.assertIsNone(view["vietnamese_sign_code"])
        self.assertIsNone(view["legal_basis_vi"])
        self.assertEqual(view["legal_documents"], [])
        self.assertEqual(view["unverified_notice_vi"], UNVERIFIED_LEGAL_NOTICE_VI)

        # Even if a synthetic unverified record carries stray legal fields, view must block them
        tampered = dict(entry)
        tampered["vietnamese_sign_code"] = "FAKE.999"
        tampered["legal_basis_vi"] = "Fake law"
        tampered["legal_documents"] = [{"document_number": "FAKE"}]
        safe_view = format_sign_law_view(tampered)
        self.assertFalse(safe_view["is_verified"])
        self.assertIsNone(safe_view["vietnamese_sign_code"])
        self.assertIsNone(safe_view["legal_basis_vi"])
        self.assertEqual(safe_view["legal_documents"], [])

    def test_no_automatic_fixed_fines_in_any_class_entry(self):
        fine_amount_pattern = re.compile(r"\b\d{3}\.\d{3}\s*đồng|\b\d+\s*triệu\s*đồng", re.IGNORECASE)
        for cid, entry in self.mapping.items():
            for field in ("description_vi", "driver_action_vi", "prohibition_vi", "legal_basis_vi", "sanction_note_vi", "notes"):
                text = str(entry.get(field) or "")
                self.assertIsNone(
                    fine_amount_pattern.search(text),
                    f"class_id={cid} field '{field}' should not hardcode a fixed fine amount: {text}",
                )

    def test_validator_rejects_fabricated_unverified_code_or_bad_url(self):
        bad_payload = copy.deepcopy(self.payload)
        bad_payload["classes"][30]["vietnamese_sign_code"] = "W.999"
        with self.assertRaises(ValueError):
            validate_law_mapping_payload(bad_payload)

        bad_url_payload = copy.deepcopy(self.payload)
        bad_url_payload["classes"][14]["source_urls"] = ["not-a-valid-url"]
        with self.assertRaises(ValueError):
            validate_law_mapping_payload(bad_url_payload)

    def test_streamlit_page_and_reference_display_helpers(self):
        spec = importlib.util.spec_from_file_location("gtsrb43_page_p9", PROJECT_ROOT / "pages" / "1_GTSRB43_DT10.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        loaded_mapping = load_class_mapping()
        self.assertEqual(len(loaded_mapping), 43)

        direct_view = format_sign_law_view(loaded_mapping[14])
        self.assertTrue(direct_view["is_verified"])
        self.assertEqual(direct_view["vietnamese_sign_code"], "P.122")
        self.assertGreaterEqual(len(direct_view["legal_documents"]), 2)
        self.assertEqual(direct_view["last_verified_date"], "2026-12-19")

        partial_view = format_sign_law_view(loaded_mapping[10])
        self.assertTrue(partial_view["is_verified"])
        self.assertEqual(partial_view["equivalence_level"], "partial")
        self.assertEqual(partial_view["vietnamese_sign_code"], "P.126")
        self.assertTrue(bool(partial_view["equivalence_comparison_vi"]))

        ref_img = load_local_reference_image(14)
        if ref_img is not None:
            self.assertEqual(ref_img.mode, "RGB")

    def test_models_and_legacy58_predictions_unaffected(self):
        sample = Image.new("RGB", (64, 64), (220, 220, 220))
        ImageDraw.Draw(sample).ellipse((8, 8, 56, 56), fill=(210, 25, 25))

        deep_model = load_deep_cnn()
        deep_a = predict_deep_cnn(deep_model, sample)
        deep_b = predict_deep_cnn(deep_model, sample)
        self.assertEqual(deep_a.class_id, deep_b.class_id)
        self.assertIn(deep_a.class_id, range(43))

        hog_rt = load_hog_svm()
        hog_res = predict_hog_svm(hog_rt, sample)
        self.assertIn(hog_res.class_id, range(43))
        self.assertIsNone(hog_res.confidence)

        legacy_model = tf.keras.models.load_model(
            PROJECT_ROOT / "best_traffic_sign_model.keras", compile=False, safe_mode=True
        )
        probs = legacy_model(np.zeros((1, 224, 224, 3), dtype=np.float32), training=False).numpy()
        self.assertEqual(probs.shape, (1, 58))


if __name__ == "__main__":
    unittest.main()
