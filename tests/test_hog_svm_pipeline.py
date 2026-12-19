"""Unit tests for GTSRB43 HOG + LinearSVC helper modules."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.gtsrb43.hog_features import HogConfig, HogFeatureExtractor, ImagePreprocessConfig
from src.gtsrb43.hog_svm import LinearSVCConfig, evaluate_predictions, fit_linear_svc, measure_inference_seconds


class HogSvmHelpersTests(unittest.TestCase):
    def test_hog_extractor_outputs_consistent_feature_length(self):
        preprocess = ImagePreprocessConfig(width=64, height=64, convert_mode="L")
        hog_cfg = HogConfig()
        extractor = HogFeatureExtractor(preprocess, hog_cfg)

        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            img_a = base / "a.png"
            img_b = base / "b.png"

            Image.new("RGB", (40, 50), "black").save(img_a)
            image = Image.new("RGB", (40, 50), "white")
            draw = ImageDraw.Draw(image)
            draw.rectangle([5, 5, 30, 30], fill="black")
            image.save(img_b)

            features, _ = extractor.extract_from_paths([img_a, img_b], labels=None, batch_size=1)

        self.assertEqual(features.shape[0], 2)
        self.assertGreater(features.shape[1], 0)
        self.assertEqual(features.dtype, np.float32)

    def test_linear_svc_fit_and_inference_helpers(self):
        rng = np.random.default_rng(42)
        x_class0 = rng.normal(loc=-1.0, scale=0.3, size=(20, 6))
        x_class1 = rng.normal(loc=1.0, scale=0.3, size=(20, 6))
        x_train = np.vstack([x_class0, x_class1]).astype(np.float32)
        y_train = np.array([0] * 20 + [1] * 20, dtype=np.int64)

        model = fit_linear_svc(
            x_train,
            y_train,
            config=LinearSVCConfig(c_value=1.0, max_iter=2000, dual="auto", class_weight=None, random_state=42, tol=1e-4),
        )

        infer = measure_inference_seconds(model, x_train)
        metrics = evaluate_predictions(y_train, infer["predictions"], [0, 1])

        self.assertEqual(len(infer["predictions"]), len(y_train))
        self.assertGreater(metrics["accuracy"], 0.9)
        self.assertIn("classification_report_text", metrics)


if __name__ == "__main__":
    unittest.main()
