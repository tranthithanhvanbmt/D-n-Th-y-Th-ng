"""Integration and input-safety tests for the Streamlit GTSRB43 adapters."""

from __future__ import annotations

import io
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

from src.gtsrb43.deep_cnn import ImageDatasetConfig, preprocess_single_image
from src.gtsrb43.image_processing import decode_uploaded_image, simulate_image_condition
from src.gtsrb43.model_loader import (
    DEEP_CNN_PATH,
    HOG_SVM_PATH,
    LABELS_PATH,
    MOBILENETV2_PATH,
    PROJECT_ROOT,
    HogSvmRuntime,
    load_class_mapping,
    load_deep_cnn,
    load_hog_svm,
    load_mobilenetv2,
)
from src.gtsrb43.predictor import (
    predict_deep_cnn,
    predict_hog_svm,
    predict_mobilenetv2,
    preprocess_deep_cnn,
    preprocess_hog,
    preprocess_mobilenetv2,
)


def make_sample_image() -> Image.Image:
    image = Image.new("RGB", (92, 72), (235, 235, 230))
    draw = ImageDraw.Draw(image)
    draw.polygon([(46, 8), (10, 62), (82, 62)], fill=(220, 25, 25), outline=(20, 20, 20))
    draw.ellipse((35, 34, 57, 56), fill=(250, 220, 20))
    return image


class StreamlitGtsrb43Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mapping = load_class_mapping()
        cls.sample = make_sample_image()

    def test_mapping_is_a_separate_complete_43_class_namespace(self):
        self.assertTrue(LABELS_PATH.is_file())
        self.assertEqual(tuple(sorted(self.mapping)), tuple(range(43)))
        self.assertEqual(self.mapping[14]["english_name"], "Stop")
        self.assertEqual(self.mapping[14]["vietnamese_sign_code"], "P.122")
        self.assertEqual(self.mapping[14]["equivalence_level"], "direct")
        self.assertIsNone(self.mapping[30]["legal_basis_vi"])
        self.assertIn("Chưa xác minh", self.mapping[30]["legal_basis_status"])

    def test_model_files_exist_without_touching_legacy_files(self):
        self.assertTrue(DEEP_CNN_PATH.is_file())
        self.assertTrue(HOG_SVM_PATH.is_file())
        self.assertTrue(MOBILENETV2_PATH.is_file())
        self.assertTrue((PROJECT_ROOT / "app.py").is_file())
        self.assertTrue((PROJECT_ROOT / "best_traffic_sign_model.keras").is_file())
        self.assertTrue((PROJECT_ROOT / "traffic_sign_model.keras").is_file())
        self.assertTrue((PROJECT_ROOT / "labels.csv").is_file())

    def test_upload_validation_rejects_bad_type_and_corrupt_image(self):
        with self.assertRaises(ValueError):
            decode_uploaded_image(b"not an image", "bad.gif")
        with self.assertRaises(ValueError):
            decode_uploaded_image(b"not an image", "bad.png")

    def test_upload_decodes_rgb_without_mutating_source_bytes(self):
        buffer = io.BytesIO()
        self.sample.save(buffer, format="PNG")
        payload = buffer.getvalue()
        decoded = decode_uploaded_image(payload, "sample.png")
        self.assertEqual(decoded.mode, "RGB")
        self.assertEqual(decoded.size, self.sample.size)
        self.assertTrue(payload.startswith(b"\x89PNG"))

    def test_condition_simulations_return_new_images_and_preserve_original(self):
        original_before = np.asarray(self.sample).copy()
        for condition in ("blur", "low_light", "noise"):
            simulated = simulate_image_condition(self.sample, condition, 0.7, seed=9)
            self.assertIsNot(simulated, self.sample)
            self.assertTrue(np.array_equal(np.asarray(self.sample), original_before))
            self.assertFalse(np.array_equal(np.asarray(simulated), original_before))
        with self.assertRaises(ValueError):
            simulate_image_condition(self.sample, "horizontal_flip", 0.5)

    def test_deep_cnn_preprocessing_matches_training_helper(self):
        batch = preprocess_deep_cnn(self.sample)
        self.assertEqual(batch.shape, (1, 64, 64, 3))
        self.assertEqual(batch.dtype, np.float32)
        with __import__("tempfile").TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sample.png"
            self.sample.save(path)
            expected = preprocess_single_image(
                path,
                ImageDatasetConfig(width=64, height=64, channels=3, batch_size=1, num_classes=43),
            )
        self.assertTrue(np.array_equal(batch, expected))

    def test_mobile_preprocessing_stays_unit_range_and_not_double_scaled(self):
        batch = preprocess_mobilenetv2(self.sample)
        self.assertEqual(batch.shape, (1, 64, 64, 3))
        self.assertGreaterEqual(float(batch.min()), 0.0)
        self.assertLessEqual(float(batch.max()), 1.0)
        model = load_mobilenetv2()
        preprocessed = model.get_layer("mobilenetv2_preprocess")(tf.convert_to_tensor(batch)).numpy()
        self.assertGreaterEqual(float(preprocessed.min()), -1.00001)
        self.assertLessEqual(float(preprocessed.max()), 1.00001)

    def test_hog_preprocessing_uses_bundle_extractor_contract(self):
        runtime = load_hog_svm()
        self.assertIsInstance(runtime, HogSvmRuntime)
        features = preprocess_hog(self.sample, runtime)
        self.assertEqual(features.shape, (1, 1764))
        self.assertEqual(features.dtype, np.float32)

    def test_all_three_gtsrb_models_load_and_predict_with_correct_score_semantics(self):
        deep_model = load_deep_cnn()
        deep_result = predict_deep_cnn(deep_model, self.sample)
        self.assertEqual(deep_result.dataset_id, "gtsrb43")
        self.assertIn(deep_result.class_id, range(43))
        self.assertEqual(deep_result.score_type, "softmax_probability")
        self.assertIsNotNone(deep_result.confidence)
        self.assertEqual(len(deep_result.top3), 3)

        hog_runtime = load_hog_svm()
        hog_result = predict_hog_svm(hog_runtime, self.sample)
        self.assertIn(hog_result.class_id, range(43))
        self.assertEqual(hog_result.score_type, "decision_score")
        self.assertIsNone(hog_result.confidence)
        self.assertEqual(len(hog_result.top3), 3)

        mobile_model = load_mobilenetv2()
        mobile_result = predict_mobilenetv2(mobile_model, self.sample)
        self.assertIn(mobile_result.class_id, range(43))
        self.assertEqual(mobile_result.score_type, "softmax_probability")
        self.assertIsNotNone(mobile_result.confidence)
        self.assertEqual(len(mobile_result.top3), 3)

    def test_missing_checkpoint_fails_explicitly_without_fallback(self):
        missing_path = PROJECT_ROOT / "models" / "gtsrb43" / "deep_cnn" / "missing_checkpoint.keras"
        with self.assertRaises(FileNotFoundError):
            load_deep_cnn(str(missing_path))

    def test_legacy58_checkpoint_still_predicts_58_classes(self):
        legacy_path = PROJECT_ROOT / "best_traffic_sign_model.keras"
        model = tf.keras.models.load_model(legacy_path, compile=False, safe_mode=True)
        sample = np.zeros((1, 224, 224, 3), dtype=np.float32)
        probabilities = model(sample, training=False).numpy()
        self.assertEqual(probabilities.shape, (1, 58))
        self.assertTrue(np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
