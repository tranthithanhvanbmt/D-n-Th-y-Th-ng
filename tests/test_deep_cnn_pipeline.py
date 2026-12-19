"""Unit tests for Deep CNN helpers (Phase 5)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

from src.gtsrb43.deep_cnn import (
    AugmentationConfig,
    DeepCnnConfig,
    ImageDatasetConfig,
    build_augmentation_layers,
    build_deep_cnn_model,
    build_tf_dataset,
    ensure_class_id_range,
    preprocess_single_image,
)


class DeepCnnHelpersTests(unittest.TestCase):
    def test_build_deep_cnn_output_shape(self):
        image_cfg = ImageDatasetConfig(width=64, height=64, channels=3, batch_size=4, num_classes=43)
        aug_cfg = AugmentationConfig()
        cnn_cfg = DeepCnnConfig()

        augmentation = build_augmentation_layers(aug_cfg, seed=42)
        model = build_deep_cnn_model(image_cfg, cnn_cfg, augmentation=augmentation)

        x = tf.random.uniform(shape=(4, 64, 64, 3), minval=0.0, maxval=1.0, dtype=tf.float32)
        y = model(x, training=False).numpy()

        self.assertEqual(y.shape, (4, 43))
        row_sums = y.sum(axis=1)
        self.assertTrue(np.allclose(row_sums, 1.0, atol=1e-4))

    def test_tf_dataset_builder_preprocesses_images(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            paths: list[Path] = []
            labels = np.array([0, 1], dtype=np.int64)

            img_a = Image.new("RGB", (40, 50), "black")
            draw = ImageDraw.Draw(img_a)
            draw.rectangle([5, 5, 30, 30], fill="red")
            path_a = base / "a.png"
            img_a.save(path_a)
            paths.append(path_a)

            img_b = Image.new("RGB", (45, 35), "white")
            draw = ImageDraw.Draw(img_b)
            draw.ellipse([8, 8, 26, 26], fill="blue")
            path_b = base / "b.png"
            img_b.save(path_b)
            paths.append(path_b)

            image_cfg = ImageDatasetConfig(width=32, height=32, channels=3, batch_size=2, num_classes=43)
            dataset = build_tf_dataset(paths, labels, image_cfg, training=False, seed=42)

            batch_x, batch_y = next(iter(dataset.take(1)))
            self.assertEqual(tuple(batch_x.shape), (2, 32, 32, 3))
            self.assertEqual(tuple(batch_y.shape), (2,))
            self.assertEqual(batch_x.dtype, tf.float32)
            self.assertTrue(float(tf.reduce_min(batch_x).numpy()) >= 0.0)
            self.assertTrue(float(tf.reduce_max(batch_x).numpy()) <= 1.0)

    def test_class_id_range_validation(self):
        ensure_class_id_range(np.array([0, 21, 42], dtype=np.int64), 0, 42)
        with self.assertRaises(ValueError):
            ensure_class_id_range(np.array([0, 43], dtype=np.int64), 0, 42)

    def test_augmentation_contrast_bounded_unit_range(self):
        aug = build_augmentation_layers(AugmentationConfig(), seed=42)
        x = tf.random.uniform(shape=(8, 32, 32, 3), minval=0.0, maxval=1.0, dtype=tf.float32)
        y = aug(x, training=True).numpy()
        self.assertGreaterEqual(float(y.min()), 0.0)
        self.assertLessEqual(float(y.max()), 1.0)

    def test_training_dataset_shuffles_across_all_classes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            paths: list[Path] = []
            labels = []
            for cls in range(43):
                p = base / f"cls_{cls:02d}.ppm"
                Image.new("RGB", (32, 32), (cls * 5, 100, 150)).save(p)
                paths.append(p)
                labels.append(cls)
            image_cfg = ImageDatasetConfig(width=32, height=32, channels=3, batch_size=16, num_classes=43)
            ds = build_tf_dataset(paths, np.array(labels, dtype=np.int64), image_cfg, training=True, seed=42)
            _, first_y = next(iter(ds.take(1)))
            self.assertGreater(int(tf.reduce_max(first_y).numpy()), 15)

    def test_preprocess_single_image_matches_contract(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            p = Path(temp_dir) / "sample.ppm"
            Image.new("RGB", (40, 30), (200, 100, 50)).save(p)
            image_cfg = ImageDatasetConfig(width=64, height=64, channels=3, batch_size=1, num_classes=43)
            batch = preprocess_single_image(p, image_cfg)
            self.assertEqual(batch.shape, (1, 64, 64, 3))
            self.assertEqual(batch.dtype, np.float32)
            self.assertGreaterEqual(float(batch.min()), 0.0)
            self.assertLessEqual(float(batch.max()), 1.0)


if __name__ == "__main__":
    unittest.main()
