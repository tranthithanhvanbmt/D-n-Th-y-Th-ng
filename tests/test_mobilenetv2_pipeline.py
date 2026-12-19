"""Unit tests for the DT10 MobileNetV2 preprocessing and model pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from src.gtsrb43.mobilenetv2 import (
    AugmentationConfig,
    MobileNetV2Config,
    MobileNetV2Preprocess,
    build_augmentation_layers,
    build_mobilenetv2_model,
    configure_fine_tuning,
    preprocess_image,
)


class MobileNetV2PipelineTests(unittest.TestCase):
    def test_preprocess_contract_maps_unit_rgb_to_minus_one_plus_one(self):
        layer = MobileNetV2Preprocess()
        x = tf.constant([[[[0.0, 0.5, 1.0]]]], dtype=tf.float32)
        actual = layer(x).numpy()
        expected = tf.keras.applications.mobilenet_v2.preprocess_input(x.numpy() * 255.0)
        self.assertTrue(np.allclose(actual, expected, atol=1e-7))
        self.assertTrue(np.allclose(actual, [[[[-1.0, 0.0, 1.0]]]], atol=1e-6))

    def test_augmentation_contract_is_unit_range_and_inference_is_identity(self):
        augmentation = build_augmentation_layers(AugmentationConfig(), seed=42)
        x = tf.random.uniform((8, 32, 32, 3), minval=0.0, maxval=1.0, seed=5)
        infer = augmentation(x, training=False)
        train = augmentation(x, training=True)
        self.assertTrue(np.array_equal(x.numpy(), infer.numpy()))
        self.assertGreaterEqual(float(tf.reduce_min(train)), 0.0)
        self.assertLessEqual(float(tf.reduce_max(train)), 1.0)
        self.assertEqual(augmentation.layers[-1].get_config()["value_range"], (0.0, 1.0))
        self.assertFalse(any(isinstance(layer, tf.keras.layers.RandomFlip) for layer in augmentation.layers))

    def test_model_has_43_softmax_outputs_and_frozen_backbone(self):
        model = build_mobilenetv2_model(MobileNetV2Config(), weights=None)
        x = tf.random.uniform((2, 64, 64, 3), minval=0.0, maxval=1.0, seed=7)
        y = model(x, training=False).numpy()
        self.assertEqual(y.shape, (2, 43))
        self.assertTrue(np.allclose(y.sum(axis=1), 1.0, atol=1e-5))
        self.assertFalse(model.get_layer("mobilenetv2_backbone").trainable)

    def test_fine_tuning_unfreezes_tail_but_keeps_batch_norm_frozen(self):
        model = build_mobilenetv2_model(MobileNetV2Config(), weights=None)
        trainable_layers = configure_fine_tuning(model, last_n_layers=20)
        backbone = model.get_layer("mobilenetv2_backbone")
        self.assertGreater(trainable_layers, 0)
        self.assertTrue(any(layer.trainable for layer in backbone.layers))
        self.assertFalse(any(
            isinstance(layer, tf.keras.layers.BatchNormalization) and layer.trainable
            for layer in backbone.layers
        ))

    def test_preprocess_image_decodes_resizes_and_scales_to_unit_range(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.png"
            Image.new("RGB", (20, 12), (255, 128, 0)).save(path)
            x = preprocess_image(path, type("ImageConfig", (), {"width": 64, "height": 64})())
        self.assertEqual(x.shape, (64, 64, 3))
        self.assertEqual(x.dtype, np.float32)
        self.assertGreaterEqual(float(x.min()), 0.0)
        self.assertLessEqual(float(x.max()), 1.0)
        self.assertTrue(np.allclose(x[0, 0], np.array([1.0, 128 / 255, 0.0], dtype=np.float32)))

    def test_registered_preprocessor_survives_keras_checkpoint_reload(self):
        model = build_mobilenetv2_model(MobileNetV2Config(), weights=None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mobilenetv2_test.keras"
            model.save(path)
            restored = tf.keras.models.load_model(path)
            output = restored(tf.zeros((1, 64, 64, 3), dtype=tf.float32), training=False).numpy()
        self.assertEqual(output.shape, (1, 43))
        self.assertTrue(np.allclose(output.sum(axis=1), 1.0, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
