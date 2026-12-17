"""Grad-CAM explainability for DenseNet121 targeting features.norm5."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from app.model_loader import LoadedModelBundle, load_selected_model
from app.predict import (
    CLASS_LABELS,
    CLASSIFICATION_THRESHOLD,
    PredictionResult,
    _validate_threshold,
    preprocess_image,
)

DEFAULT_TARGET_LAYER = "features.norm5"


class GradCAMError(RuntimeError):
    """Raised when Grad-CAM computation cannot be completed."""


@dataclass
class GradCAMResult:
    """Container for Grad-CAM heatmap, overlay, and associated prediction."""

    heatmap: np.ndarray
    overlay_image: Image.Image
    target_class: int
    target_label: str
    target_layer: str
    prediction: PredictionResult


@contextmanager
def _disable_inplace_relu(model: nn.Module) -> Iterator[None]:
    """Temporarily set nn.ReLU(inplace=True) modules to inplace=False."""
    modified: list[tuple[nn.ReLU, bool]] = []
    for module in model.modules():
        if isinstance(module, nn.ReLU) and module.inplace:
            modified.append((module, module.inplace))
            module.inplace = False
    try:
        yield
    finally:
        for module, prev_inplace in modified:
            module.inplace = prev_inplace


def _apply_jet_colormap(heatmap: np.ndarray) -> np.ndarray:
    """Map a normalized [0, 1] 2D heatmap to an uint8 RGB Jet visualization."""
    clipped = np.clip(heatmap, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * clipped - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * clipped - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * clipped - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def create_gradcam_overlay(
    rgb_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> Image.Image:
    """Blend a normalized Grad-CAM heatmap onto an RGB image."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"Overlay alpha must be in [0.0, 1.0], got {alpha}.")

    colored = Image.fromarray(_apply_jet_colormap(heatmap), mode="RGB")
    if colored.size != rgb_image.size:
        colored = colored.resize(rgb_image.size, Image.Resampling.BILINEAR)

    base_arr = np.asarray(rgb_image, dtype=np.float32)
    heat_arr = np.asarray(colored, dtype=np.float32)
    blended = (1.0 - alpha) * base_arr + alpha * heat_arr
    return Image.fromarray(np.clip(blended, 0.0, 255.0).astype(np.uint8), mode="RGB")


class DenseNetGradCAM:
    """Grad-CAM generator using DenseNet121 `features.norm5`.

    Note on inplace ReLU avoidance:
      torchvision's `DenseNet.forward` calls `F.relu(features, inplace=True)` directly
      on the output of `self.features(x)` (which is `features.norm5`). Calling that
      inplace ReLU after a forward hook causes PyTorch autograd to raise a RuntimeError
      during `register_full_backward_hook`. We avoid this by calling `model.features(x)`
      and applying `F.relu(features, inplace=False)` before pooling and classification,
      which is mathematically identical and leaves model weights untouched.
    """

    def __init__(self, bundle: LoadedModelBundle) -> None:
        self.bundle = bundle
        self.model = bundle.model
        if not hasattr(self.model, "features") or not hasattr(self.model.features, "norm5"):
            raise GradCAMError(
                "Loaded model does not expose the expected 'features.norm5' layer."
            )
        self.target_layer = self.model.features.norm5

    def _forward_without_inplace_head(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Execute DenseNet121 forward pass using non-inplace ReLU after norm5."""
        features = self.model.features(input_tensor)
        activated = F.relu(features, inplace=False)
        pooled = F.adaptive_avg_pool2d(activated, (1, 1))
        flattened = torch.flatten(pooled, 1)
        return self.model.classifier(flattened)

    def generate(
        self,
        input_tensor: torch.Tensor,
        rgb_image: Image.Image | None = None,
        target_class: int | None = None,
        threshold: float = CLASSIFICATION_THRESHOLD,
        overlay_alpha: float = 0.4,
    ) -> GradCAMResult:
        """Compute a normalized [0, 1] Grad-CAM heatmap and RGB overlay.

        Args:
            input_tensor: Preprocessed input tensor of shape `(1, 3, H, W)`.
            rgb_image: Original RGB PIL image for creating the blended overlay.
            target_class: Class index (`0` or `1`) to explain. If `None`, explains
                the model's predicted class.
            threshold: Classification threshold (default `0.5`).
            overlay_alpha: Blending weight for the heatmap overlay.

        Returns:
            GradCAMResult with `(H, W)` float32 heatmap in `[0, 1]` and overlay image.
        """
        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1 or input_tensor.shape[1] != 3:
            raise ValueError(
                f"Expected input tensor shape (1, 3, H, W), got {tuple(input_tensor.shape)}."
            )
        if target_class is not None and target_class not in CLASS_LABELS:
            raise ValueError(
                f"target_class must be None or one of {list(CLASS_LABELS)}, got {target_class}."
            )
        valid_threshold = _validate_threshold(threshold)

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def forward_hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            activations.append(output)

        def backward_hook(
            _module: nn.Module,
            _grad_input: tuple[torch.Tensor | None, ...],
            grad_output: tuple[torch.Tensor | None, ...],
        ) -> None:
            if grad_output[0] is not None:
                gradients.append(grad_output[0])

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        fwd_handle = self.target_layer.register_forward_hook(forward_hook)
        bwd_handle = self.target_layer.register_full_backward_hook(backward_hook)

        try:
            with _disable_inplace_relu(self.model), torch.enable_grad():
                x = input_tensor.to(self.bundle.device)
                logits = self._forward_without_inplace_head(x)

                probs = torch.softmax(logits.detach(), dim=1)[0]
                non_fracture_prob = float(probs[0].item())
                fracture_prob = float(probs[1].item())
                predicted_class = 1 if fracture_prob >= valid_threshold else 0
                prediction = PredictionResult(
                    predicted_class=predicted_class,
                    fracture_probability=fracture_prob,
                    non_fracture_probability=non_fracture_prob,
                    prediction_label=CLASS_LABELS[predicted_class],
                    threshold=valid_threshold,
                )

                resolved_target = predicted_class if target_class is None else target_class
                score = logits[0, resolved_target]
                score.backward()
        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            self.model.zero_grad(set_to_none=True)

        if not activations or not gradients:
            raise GradCAMError(
                "Grad-CAM hooks did not capture both activations and gradients."
            )

        act = activations[0].detach()
        grad = gradients[0].detach()

        # Global average pooling of gradients across spatial dimensions (H, W).
        weights = torch.mean(grad, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * act, dim=1, keepdim=True)
        cam = F.relu(cam)

        target_height, target_width = input_tensor.shape[2], input_tensor.shape[3]
        cam_upsampled = F.interpolate(
            cam,
            size=(target_height, target_width),
            mode="bilinear",
            align_corners=False,
        )

        heatmap = cam_upsampled.squeeze().cpu().numpy().astype(np.float32)
        cam_min = float(np.min(heatmap))
        cam_max = float(np.max(heatmap))
        if cam_max - cam_min > 1e-8:
            heatmap = (heatmap - cam_min) / (cam_max - cam_min)
        else:
            heatmap = np.zeros_like(heatmap, dtype=np.float32)

        if rgb_image is None:
            overlay_base = Image.new("RGB", (target_width, target_height))
        else:
            overlay_base = rgb_image
        overlay_image = create_gradcam_overlay(
            rgb_image=overlay_base,
            heatmap=heatmap,
            alpha=overlay_alpha,
        )

        return GradCAMResult(
            heatmap=heatmap,
            overlay_image=overlay_image,
            target_class=resolved_target,
            target_label=CLASS_LABELS[resolved_target],
            target_layer=DEFAULT_TARGET_LAYER,
            prediction=prediction,
        )


def generate_gradcam(
    image_source: str | Path | bytes | bytearray | BinaryIO | Image.Image,
    bundle: LoadedModelBundle | None = None,
    target_class: int | None = None,
    threshold: float = CLASSIFICATION_THRESHOLD,
    overlay_alpha: float = 0.4,
) -> GradCAMResult:
    """Preprocess an X-ray image and generate a Grad-CAM explanation."""
    model_bundle = bundle if bundle is not None else load_selected_model()
    rgb_image, input_tensor = preprocess_image(
        image_source=image_source,
        image_size=model_bundle.image_size,
        mean=model_bundle.mean,
        std=model_bundle.std,
    )
    explainer = DenseNetGradCAM(model_bundle)
    return explainer.generate(
        input_tensor=input_tensor,
        rgb_image=rgb_image,
        target_class=target_class,
        threshold=threshold,
        overlay_alpha=overlay_alpha,
    )
