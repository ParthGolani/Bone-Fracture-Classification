"""Backend verification tests for DenseNet121 model loading, prediction, and Grad-CAM."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from app.gradcam import DEFAULT_TARGET_LAYER, DenseNetGradCAM, generate_gradcam
from app.model_loader import (
    DEFAULT_CHECKPOINT_PATH,
    LoadedModelBundle,
    ModelLoadError,
    load_selected_model,
)
from app.predict import (
    CLASSIFICATION_THRESHOLD,
    InvalidImageError,
    predict_image,
    preprocess_image,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = PROJECT_ROOT / "Dataset" / "Original_Classification" / "images"
FRACTURED_TEST_IMAGE = IMAGES_DIR / "IMG0002527.jpg"
NON_FRACTURED_TEST_IMAGE = IMAGES_DIR / "IMG0000550.jpg"


class TestBackendPipeline(unittest.TestCase):
    """End-to-end backend tests using the selected DenseNet121 checkpoint."""

    bundle: LoadedModelBundle

    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_selected_model(DEFAULT_CHECKPOINT_PATH, device="cpu")

    def test_checkpoint_loaded_correctly(self) -> None:
        self.assertEqual(self.bundle.model_name, "DenseNet121")
        self.assertEqual(self.bundle.tag, "baseline")
        self.assertEqual(self.bundle.image_size, 224)
        self.assertEqual(self.bundle.mean, (0.485, 0.456, 0.406))
        self.assertEqual(self.bundle.std, (0.229, 0.224, 0.225))
        self.assertFalse(self.bundle.model.training)
        self.assertEqual(self.bundle.model.classifier.in_features, 1024)
        self.assertEqual(self.bundle.model.classifier.out_features, 2)

    def test_model_loading_error_handling(self) -> None:
        with self.assertRaises(ModelLoadError):
            load_selected_model(PROJECT_ROOT / "Models" / "nonexistent.pth")

        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_ckpt = Path(tmp_dir) / "bad.pth"
            torch.save({"invalid": 123}, bad_ckpt)
            with self.assertRaises(ModelLoadError):
                load_selected_model(bad_ckpt)

    def test_preprocessing_and_invalid_image_handling(self) -> None:
        self.assertTrue(FRACTURED_TEST_IMAGE.is_file(), "Test X-ray image not found.")
        rgb_image, tensor = preprocess_image(FRACTURED_TEST_IMAGE)
        self.assertEqual(rgb_image.mode, "RGB")
        self.assertEqual(tuple(tensor.shape), (1, 3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertTrue(torch.isfinite(tensor).all().item())

        with self.assertRaises(InvalidImageError):
            preprocess_image(PROJECT_ROOT / "Dataset" / "missing_image.jpg")

        with self.assertRaises(InvalidImageError):
            preprocess_image(b"not-a-valid-image-payload")

        with self.assertRaises(InvalidImageError):
            preprocess_image(b"")

    def test_prediction_on_test_xray_images(self) -> None:
        fractured_pred = predict_image(FRACTURED_TEST_IMAGE, bundle=self.bundle)
        expected_keys = {
            "predicted_class",
            "fracture_probability",
            "non_fracture_probability",
            "prediction_label",
            "threshold",
            "disclaimer",
        }
        self.assertTrue(expected_keys.issubset(fractured_pred.keys()))
        self.assertEqual(fractured_pred["threshold"], CLASSIFICATION_THRESHOLD)
        self.assertEqual(fractured_pred["predicted_class"], 1)
        self.assertEqual(fractured_pred["prediction_label"], "Fractured")
        self.assertAlmostEqual(
            fractured_pred["fracture_probability"]
            + fractured_pred["non_fracture_probability"],
            1.0,
            places=5,
        )
        self.assertGreater(fractured_pred["fracture_probability"], 0.99)

        non_fractured_pred = predict_image(NON_FRACTURED_TEST_IMAGE, bundle=self.bundle)
        self.assertEqual(non_fractured_pred["predicted_class"], 0)
        self.assertEqual(non_fractured_pred["prediction_label"], "Non-fractured")
        self.assertLess(non_fractured_pred["fracture_probability"], 0.01)

    def test_gradcam_heatmap_dimensions_and_values(self) -> None:
        result = generate_gradcam(FRACTURED_TEST_IMAGE, bundle=self.bundle)
        self.assertEqual(result.target_layer, DEFAULT_TARGET_LAYER)
        self.assertEqual(result.target_class, 1)
        self.assertEqual(result.target_label, "Fractured")

        self.assertIsInstance(result.heatmap, np.ndarray)
        self.assertEqual(result.heatmap.shape, (224, 224))
        self.assertEqual(result.heatmap.dtype, np.float32)
        self.assertTrue(np.isfinite(result.heatmap).all())
        self.assertGreaterEqual(float(np.min(result.heatmap)), 0.0)
        self.assertLessEqual(float(np.max(result.heatmap)), 1.0)
        self.assertGreater(float(np.max(result.heatmap)), 0.0)

        self.assertIsInstance(result.overlay_image, Image.Image)
        self.assertEqual(result.overlay_image.mode, "RGB")

        # Verify consistency with standalone prediction and repeat call without hook leaks.
        standalone_pred = predict_image(FRACTURED_TEST_IMAGE, bundle=self.bundle)
        self.assertAlmostEqual(
            result.prediction.fracture_probability,
            standalone_pred["fracture_probability"],
            places=6,
        )

        # Ensure targeting class 0 and consecutive calls also succeed without inplace conflicts.
        _, tensor = preprocess_image(NON_FRACTURED_TEST_IMAGE)
        explainer = DenseNetGradCAM(self.bundle)
        second = explainer.generate(tensor, target_class=0)
        self.assertEqual(second.heatmap.shape, (224, 224))
        self.assertTrue(np.isfinite(second.heatmap).all())
        self.assertGreaterEqual(float(np.min(second.heatmap)), 0.0)
        self.assertLessEqual(float(np.max(second.heatmap)), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
