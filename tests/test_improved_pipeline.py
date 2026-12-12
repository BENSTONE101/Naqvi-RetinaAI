"""Smoke tests for the improved ResNet50 preprocessing and model pipeline."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from src.data.fundus_preprocessing import (
    IMAGE_SIZE,
    preprocess_fundus_bytes,
    preprocess_fundus_rgb_uint8,
)
from src.models.predict import predict_improved_image
from src.models.train_improved_resnet50 import (
    MODEL_PATH,
    build_improved_resnet50,
    compute_soft_class_weights,
    configure_runtime,
    make_dataset,
)


class ImprovedPipelineSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_runtime()

    def _make_synthetic_fundus(self):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.circle(img, (320, 240), 180, (180, 110, 60), -1)
        cv2.circle(img, (280, 210), 12, (230, 220, 180), -1)
        return img

    def test_preprocessing_shapes_and_bytes(self):
        synthetic = self._make_synthetic_fundus()
        u8 = preprocess_fundus_rgb_uint8(synthetic)
        self.assertEqual(u8.shape, (IMAGE_SIZE, IMAGE_SIZE, 3))
        self.assertEqual(u8.dtype, np.uint8)

        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(synthetic, cv2.COLOR_RGB2BGR))
        self.assertTrue(ok)
        f32 = preprocess_fundus_bytes(encoded.tobytes())
        self.assertEqual(f32.shape, (IMAGE_SIZE, IMAGE_SIZE, 3))
        self.assertEqual(f32.dtype, np.float32)
        self.assertTrue(np.isfinite(f32).all())

    def test_soft_class_weights(self):
        labels = np.array([0] * 100 + [1] * 20 + [2] * 50 + [3] * 10 + [4] * 15)
        weights = compute_soft_class_weights(labels, power=0.5)
        self.assertEqual(set(weights.keys()), {0, 1, 2, 3, 4})
        self.assertGreater(weights[3], weights[2])
        self.assertGreater(weights[2], weights[0])
        self.assertAlmostEqual(np.mean(list(weights.values())), 1.0, places=5)

    def test_model_step_and_save_reload(self):
        synthetic = preprocess_fundus_rgb_uint8(self._make_synthetic_fundus())
        images = np.stack([synthetic] * 4, axis=0)
        labels = np.array([0, 1, 2, 3], dtype=np.int32)
        ds = make_dataset(images, labels, training=True)

        model, _ = build_improved_resnet50()
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
            metrics=["accuracy"],
        )
        history = model.fit(ds, epochs=1, verbose=0)
        self.assertTrue(np.isfinite(history.history["loss"][0]))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / "smoke.keras"
            model.save(tmp_path)
            reloaded = tf.keras.models.load_model(tmp_path)
            probs = reloaded.predict(ds, verbose=0)
            self.assertEqual(probs.shape, (4, 5))
            np.testing.assert_allclose(probs.sum(axis=1), np.ones(4), atol=1e-4)

    def test_predict_improved_image_end_to_end(self):
        if not MODEL_PATH.exists():
            self.skipTest("Trained improved model not present.")
        model = tf.keras.models.load_model(MODEL_PATH)
        ok, encoded = cv2.imencode(
            ".png", cv2.cvtColor(self._make_synthetic_fundus(), cv2.COLOR_RGB2BGR)
        )
        self.assertTrue(ok)
        pred_class, probs = predict_improved_image(
            encoded.tobytes(),
            model,
            class_multipliers=[0.5618, 0.5618, 1.4607, 1.2921, 1.1236],
        )
        self.assertIn(pred_class, range(5))
        self.assertEqual(probs.shape, (5,))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
        self.assertEqual(pred_class, int(np.argmax(probs)))


if __name__ == "__main__":
    unittest.main()
