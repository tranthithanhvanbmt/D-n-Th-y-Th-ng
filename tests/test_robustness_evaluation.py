"""Unit tests for Phase 8 Robustness Evaluation utilities (DT10 GTSRB43)."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.gtsrb43.robustness_evaluation import (
    CLASS_IDS,
    CONDITION_BY_ID,
    CONDITION_SPECS,
    apply_condition,
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_low_light,
    compute_classification_metrics,
    compute_degradation_deltas,
    load_hog_svm_runtime,
    load_keras_runtime,
    preprocess_image_for_hog,
    preprocess_image_for_keras_unit_rgb,
    verify_robustness_manifest,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "gtsrb43_track_split_seed42_decontaminated.csv"


def _make_test_sign_image() -> Image.Image:
    img = Image.new("RGB", (64, 64), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.ellipse((8, 8, 56, 56), fill=(210, 30, 30), outline=(20, 20, 20), width=3)
    draw.rectangle((16, 26, 48, 38), fill=(255, 255, 255))
    return img


class RobustnessEvaluationTests(unittest.TestCase):
    def test_verify_robustness_manifest_counts_and_zero_leakage(self):
        rob_df, rob_paths, rob_labels, audit = verify_robustness_manifest(MANIFEST_PATH, PROJECT_ROOT)
        self.assertEqual(len(rob_df), 3840)
        self.assertEqual(len(rob_paths), 3840)
        self.assertEqual(len(rob_labels), 3840)
        self.assertEqual(audit["split_counts"], {"train": 31221, "validation": 4140, "robustness": 3840})
        self.assertEqual(audit["sources"], ["train"])
        self.assertEqual(audit["robustness_classes_count"], 43)
        self.assertEqual(audit["robustness_class_id_min"], 0)
        self.assertEqual(audit["robustness_class_id_max"], 42)
        self.assertEqual(audit["track_leakage_total"], 0)
        self.assertEqual(audit["cross_split_hash_overlap_total"], 0)
        self.assertEqual(audit["robustness_vs_train_val_hash_overlap"], 0)
        self.assertEqual(audit["robustness_vs_train_val_track_overlap"], 0)
        self.assertFalse(audit["official_test_used"])

    def test_degradations_preserve_original_are_bounded_and_deterministic(self):
        original = _make_test_sign_image()
        before = np.asarray(original).copy()

        for spec in CONDITION_SPECS:
            out_a = apply_condition(original, spec, sample_index=7, base_seed=42)
            out_b = apply_condition(original, spec, sample_index=7, base_seed=42)
            self.assertIsNot(out_a, original)
            self.assertEqual(out_a.mode, "RGB")
            self.assertEqual(out_a.size, original.size)

            arr_a = np.asarray(out_a)
            arr_b = np.asarray(out_b)
            self.assertEqual(arr_a.dtype, np.uint8)
            self.assertTrue(np.array_equal(arr_a, arr_b), f"Non-deterministic output for {spec.condition_id}")
            self.assertTrue(np.array_equal(np.asarray(original), before), f"Original mutated by {spec.condition_id}")

            if spec.condition_id == "clean":
                self.assertTrue(np.array_equal(arr_a, before))
            else:
                self.assertFalse(np.array_equal(arr_a, before), f"{spec.condition_id} produced unchanged image")

    def test_blur_low_light_and_noise_severity_monotonicity(self):
        original = _make_test_sign_image()
        orig_arr = np.asarray(original, dtype=np.float32)

        # Low light mean intensity decreases monotonically with severity
        ll_mild = np.asarray(apply_low_light(original, 0.70), dtype=np.float32).mean()
        ll_med = np.asarray(apply_low_light(original, 0.45), dtype=np.float32).mean()
        ll_heavy = np.asarray(apply_low_light(original, 0.25), dtype=np.float32).mean()
        self.assertGreater(orig_arr.mean(), ll_mild)
        self.assertGreater(ll_mild, ll_med)
        self.assertGreater(ll_med, ll_heavy)

        # Blur reduces high-frequency horizontal gradient monotonically
        def _grad_energy(img: Image.Image) -> float:
            arr = np.asarray(img, dtype=np.float32)
            return float(np.mean(np.abs(np.diff(arr, axis=1))))

        g_clean = _grad_energy(original)
        g_mild = _grad_energy(apply_gaussian_blur(original, 3, 0.8))
        g_med = _grad_energy(apply_gaussian_blur(original, 5, 1.5))
        g_heavy = _grad_energy(apply_gaussian_blur(original, 7, 2.5))
        self.assertGreater(g_clean, g_mild)
        self.assertGreater(g_mild, g_med)
        self.assertGreater(g_med, g_heavy)

        # Noise MSE vs original increases monotonically
        def _mse(img: Image.Image) -> float:
            arr = np.asarray(img, dtype=np.float32)
            return float(np.mean((arr - orig_arr) ** 2))

        m_mild = _mse(apply_gaussian_noise(original, 10.0, seed=101))
        m_med = _mse(apply_gaussian_noise(original, 25.0, seed=101))
        m_heavy = _mse(apply_gaussian_noise(original, 45.0, seed=101))
        self.assertGreater(m_med, m_mild)
        self.assertGreater(m_heavy, m_med)

    def test_combined_conditions_respect_order(self):
        original = _make_test_sign_image()
        # Verify combo_low_light_noise == noise(low_light(img))
        spec = CONDITION_BY_ID["combo_low_light_noise"]
        expected = apply_gaussian_noise(apply_low_light(original, 0.45), 25.0, seed=42 + spec.seed_offset + 3)
        actual = apply_condition(original, spec, sample_index=3, base_seed=42)
        self.assertTrue(np.array_equal(np.asarray(actual), np.asarray(expected)))

    def test_metrics_and_degradation_deltas(self):
        y_true = np.array(CLASS_IDS * 2, dtype=np.int64)
        y_clean = y_true.copy()
        y_deg = y_true.copy()
        y_deg[0] = 1  # introduce 1 error on class 0
        y_deg[43] = 1  # introduce 2nd error on class 0 (recall becomes 0)

        m_clean = compute_classification_metrics(y_true, y_clean)
        m_deg = compute_classification_metrics(y_true, y_deg)
        deltas = compute_degradation_deltas(m_clean, m_deg)

        self.assertEqual(m_clean["correct_count"], 86)
        self.assertEqual(m_clean["error_count"], 0)
        self.assertEqual(m_deg["correct_count"], 84)
        self.assertEqual(m_deg["error_count"], 2)
        self.assertEqual(len(m_deg["confusion_matrix"]), 43)
        self.assertEqual(len(m_deg["confusion_matrix"][0]), 43)
        self.assertAlmostEqual(deltas["accuracy_drop_vs_clean"], 2.0 / 86.0, places=6)
        self.assertGreater(deltas["f1_macro_drop_vs_clean"], 0.0)
        self.assertEqual(deltas["most_affected_classes"][0]["class_id"], 0)

    def test_three_model_preprocessing_contracts(self):
        img = _make_test_sign_image()

        hog_rt = load_hog_svm_runtime(PROJECT_ROOT)
        hog_feat = preprocess_image_for_hog(img, hog_rt)
        self.assertEqual(hog_feat.shape, (1764,))
        self.assertEqual(hog_feat.dtype, np.float32)

        unit_rgb = preprocess_image_for_keras_unit_rgb(img)
        self.assertEqual(unit_rgb.shape, (64, 64, 3))
        self.assertEqual(unit_rgb.dtype, np.float32)
        self.assertGreaterEqual(float(unit_rgb.min()), 0.0)
        self.assertLessEqual(float(unit_rgb.max()), 1.0)

        cnn_rt = load_keras_runtime(PROJECT_ROOT, "deep_cnn")
        cnn_probs = cnn_rt.model(unit_rgb[None, ...], training=False).numpy()
        self.assertEqual(cnn_probs.shape, (1, 43))
        self.assertTrue(np.allclose(cnn_probs.sum(axis=1), 1.0, atol=1e-4))

        mob_rt = load_keras_runtime(PROJECT_ROOT, "mobilenetv2")
        mob_probs = mob_rt.model(unit_rgb[None, ...], training=False).numpy()
        self.assertEqual(mob_probs.shape, (1, 43))
        self.assertTrue(np.allclose(mob_probs.sum(axis=1), 1.0, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
