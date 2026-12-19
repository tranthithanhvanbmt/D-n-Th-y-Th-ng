"""Unit and system verification tests for Phase 10 Official Test evaluation & Streamlit handover."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

from src.gtsrb43.image_processing import simulate_image_condition
from src.gtsrb43.model_loader import load_class_mapping, load_hog_svm
from src.gtsrb43.official_test_evaluation import (
    EXPECTED_OFFICIAL_TEST_COUNT,
    compute_official_test_metrics,
    verify_official_test_dataset,
)
from src.gtsrb43.predictor import predict_hog_svm
from src.gtsrb43.robustness_evaluation import CLASS_IDS
from src.gtsrb43.traffic_law import UNVERIFIED_LEGAL_NOTICE_VI, format_sign_law_view


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class OfficialTestAndHandoverTests(unittest.TestCase):
    def test_verify_official_test_dataset_integrity_and_isolation(self):
        gt_df, paths, labels, audit = verify_official_test_dataset(PROJECT_ROOT)
        self.assertEqual(len(gt_df), EXPECTED_OFFICIAL_TEST_COUNT)
        self.assertEqual(len(paths), EXPECTED_OFFICIAL_TEST_COUNT)
        self.assertEqual(len(labels), EXPECTED_OFFICIAL_TEST_COUNT)
        self.assertEqual(audit["official_test_images_count"], 12630)
        self.assertEqual(audit["official_test_classes_count"], 43)
        self.assertEqual(audit["class_id_min"], 0)
        self.assertEqual(audit["class_id_max"], 42)
        self.assertEqual(audit["missing_files"], 0)
        self.assertEqual(audit["sha256_overlap_with_decontaminated_dev"], 0)
        self.assertEqual(audit["path_overlap_with_decontaminated_dev"], 0)
        self.assertFalse(audit["roi_crop_used"])
        self.assertFalse(audit["augmentation_used"])
        self.assertFalse(audit["horizontal_flip_used"])

    def test_compute_official_test_metrics_macro_weighted_and_confusion(self):
        y_true = np.array(CLASS_IDS * 2, dtype=np.int64)
        y_pred = y_true.copy()
        y_pred[0] = 1

        metrics = compute_official_test_metrics(y_true, y_pred)
        for key in (
            "accuracy",
            "precision_macro",
            "precision_weighted",
            "recall_macro",
            "recall_weighted",
            "f1_macro",
            "f1_weighted",
        ):
            self.assertIn(key, metrics)
            self.assertGreaterEqual(metrics[key], 0.0)
            self.assertLessEqual(metrics[key], 1.0)
        self.assertEqual(metrics["total_count"], 86)
        self.assertEqual(metrics["correct_count"], 85)
        self.assertEqual(metrics["error_count"], 1)
        self.assertEqual(len(metrics["confusion_matrix"]), 43)
        self.assertEqual(len(metrics["confusion_matrix"][0]), 43)
        self.assertEqual(metrics["top_confusion_pairs"][0], {"true_class_id": 0, "pred_class_id": 1, "count": 1})

    def test_streamlit_system_handover_checklist(self):
        # 1. GTSRB43 page has all 3 models with Deep CNN default
        spec = importlib.util.spec_from_file_location("gtsrb43_p10", PROJECT_ROOT / "pages" / "1_GTSRB43_DT10.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(list(mod.MODEL_CHOICES.values()), ["deep_cnn", "hog_svm", "mobilenetv2"])

        # 2. Equivalence display covers direct / partial / unverified and Class 30 stays unverified
        mapping = load_class_mapping()
        self.assertEqual(format_sign_law_view(mapping[14])["equivalence_level"], "direct")
        self.assertEqual(format_sign_law_view(mapping[10])["equivalence_level"], "partial")
        v30 = format_sign_law_view(mapping[30])
        self.assertEqual(v30["equivalence_level"], "unverified")
        self.assertFalse(v30["is_verified"])
        self.assertIsNone(v30["vietnamese_sign_code"])
        self.assertEqual(v30["unverified_notice_vi"], UNVERIFIED_LEGAL_NOTICE_VI)

        # 3. HOG-SVM never produces fake confidence; simulations never overwrite original
        img = Image.new("RGB", (64, 64), (210, 210, 210))
        ImageDraw.Draw(img).ellipse((10, 10, 54, 54), fill=(200, 30, 30))
        before = np.asarray(img).copy()
        for cond in ("blur", "low_light", "noise"):
            sim = simulate_image_condition(img, cond, 0.5, seed=42)
            self.assertIsNot(sim, img)
            self.assertTrue(np.array_equal(np.asarray(img), before))

        hog_res = predict_hog_svm(load_hog_svm(), img)
        self.assertEqual(hog_res.score_type, "decision_score")
        self.assertIsNone(hog_res.confidence)

        # 4. Legacy58 remains isolated and predicts 58 classes
        legacy_app_text = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn("best_traffic_sign_model.keras", legacy_app_text)
        self.assertIn("labels.csv", legacy_app_text)
        self.assertNotIn("gtsrb43", legacy_app_text)
        legacy_model = tf.keras.models.load_model(
            PROJECT_ROOT / "best_traffic_sign_model.keras", compile=False, safe_mode=True
        )
        self.assertEqual(tuple(legacy_model.output_shape), (None, 58))


if __name__ == "__main__":
    unittest.main()
