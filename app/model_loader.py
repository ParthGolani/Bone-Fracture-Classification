"""Model loading utilities for the selected DenseNet121 baseline checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Tuple

import torch
import torch.nn as nn
from torchvision import models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT_PATH = (
    PROJECT_ROOT / "Models" / "Best_Model" / "DenseNet121_selected_baseline.pth"
)

EXPECTED_MODEL_NAME = "DenseNet121"
EXPECTED_NUM_CLASSES = 2
EXPECTED_IN_FEATURES = 1024
DEFAULT_IMAGE_SIZE = 224
DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)
REQUIRED_CHECKPOINT_KEYS = (
    "model_name",
    "tag",
    "state_dict",
    "best_val_f1",
    "image_size",
    "mean",
    "std",
)


class ModelLoadError(RuntimeError):
    """Raised when the model checkpoint cannot be validated or loaded."""


@dataclass(frozen=True)
class LoadedModelBundle:
    """Container holding the loaded DenseNet121 model and checkpoint metadata."""

    model: nn.Module
    checkpoint_path: Path
    device: torch.device
    model_name: str
    tag: str
    best_val_f1: float
    image_size: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve the target torch.device, defaulting to CUDA if available else CPU."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        resolved = torch.device(device)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ModelLoadError(f"Invalid compute device '{device}': {exc}") from exc

    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ModelLoadError("CUDA device was requested, but CUDA is not available.")
    return resolved


def build_densenet121_classifier(num_classes: int = EXPECTED_NUM_CLASSES) -> nn.Module:
    """Build an uninitialized DenseNet121 model with a 2-class linear head."""
    model = models.densenet121(weights=None)
    in_features = model.classifier.in_features
    if in_features != EXPECTED_IN_FEATURES:
        raise ModelLoadError(
            f"Unexpected DenseNet121 classifier input size: {in_features} "
            f"(expected {EXPECTED_IN_FEATURES})."
        )
    model.classifier = nn.Linear(in_features, num_classes)
    return model


def _validate_norm_stats(values: Any, name: str) -> Tuple[float, float, float]:
    """Validate 3-channel normalization mean/std sequences from the checkpoint."""
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ModelLoadError(
            f"Checkpoint field '{name}' must be a 3-element sequence, got {values!r}."
        )
    try:
        parsed = tuple(float(v) for v in values)
    except (TypeError, ValueError) as exc:
        raise ModelLoadError(
            f"Checkpoint field '{name}' contains non-numeric values: {values!r}."
        ) from exc
    if name == "std" and any(v <= 0.0 for v in parsed):
        raise ModelLoadError(f"Checkpoint field 'std' must be positive, got {parsed}.")
    return parsed  # type: ignore[return-value]


def _validate_checkpoint_dict(checkpoint: Any, checkpoint_path: Path) -> dict[str, Any]:
    """Validate structure and metadata of the loaded checkpoint dictionary."""
    if not isinstance(checkpoint, dict):
        raise ModelLoadError(
            f"Checkpoint at '{checkpoint_path}' must be a dictionary, "
            f"got {type(checkpoint).__name__}."
        )

    missing_keys = [key for key in REQUIRED_CHECKPOINT_KEYS if key not in checkpoint]
    if missing_keys:
        raise ModelLoadError(
            f"Checkpoint at '{checkpoint_path}' is missing required keys: {missing_keys}."
        )

    if checkpoint["model_name"] != EXPECTED_MODEL_NAME:
        raise ModelLoadError(
            f"Unsupported checkpoint model_name '{checkpoint['model_name']}' "
            f"(expected '{EXPECTED_MODEL_NAME}')."
        )

    state_dict = checkpoint["state_dict"]
    if not isinstance(state_dict, dict) or not state_dict:
        raise ModelLoadError("Checkpoint 'state_dict' must be a non-empty dictionary.")

    classifier_weight = state_dict.get("classifier.weight")
    classifier_bias = state_dict.get("classifier.bias")
    if classifier_weight is None or classifier_bias is None:
        raise ModelLoadError(
            "Checkpoint 'state_dict' is missing 'classifier.weight' or 'classifier.bias'."
        )
    if tuple(classifier_weight.shape) != (EXPECTED_NUM_CLASSES, EXPECTED_IN_FEATURES):
        raise ModelLoadError(
            f"Unexpected classifier.weight shape {tuple(classifier_weight.shape)}; "
            f"expected {(EXPECTED_NUM_CLASSES, EXPECTED_IN_FEATURES)}."
        )
    if tuple(classifier_bias.shape) != (EXPECTED_NUM_CLASSES,):
        raise ModelLoadError(
            f"Unexpected classifier.bias shape {tuple(classifier_bias.shape)}; "
            f"expected {(EXPECTED_NUM_CLASSES,)}."
        )

    image_size = checkpoint["image_size"]
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size <= 0:
        raise ModelLoadError(
            f"Checkpoint 'image_size' must be a positive integer, got {image_size!r}."
        )

    return checkpoint


def load_selected_model(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    device: str | torch.device | None = None,
) -> LoadedModelBundle:
    """Load the selected DenseNet121 baseline checkpoint in evaluation mode.

    Args:
        checkpoint_path: Path to the `.pth` checkpoint dictionary.
        device: Target compute device (`"cpu"`, `"cuda"`, or None for auto-select).

    Returns:
        LoadedModelBundle containing the eval-mode model and checkpoint metadata.

    Raises:
        ModelLoadError: If the checkpoint is missing, invalid, or incompatible.
    """
    resolved_path = Path(checkpoint_path)
    if not resolved_path.is_file():
        raise ModelLoadError(f"Model checkpoint not found at '{resolved_path}'.")

    target_device = resolve_device(device)

    try:
        raw_checkpoint = torch.load(
            resolved_path, map_location=target_device, weights_only=False
        )
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to read PyTorch checkpoint '{resolved_path}': {exc}"
        ) from exc

    checkpoint = _validate_checkpoint_dict(raw_checkpoint, resolved_path)
    mean = _validate_norm_stats(checkpoint["mean"], "mean")
    std = _validate_norm_stats(checkpoint["std"], "std")

    model = build_densenet121_classifier(num_classes=EXPECTED_NUM_CLASSES)
    try:
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    except RuntimeError as exc:
        raise ModelLoadError(
            f"Failed to load state_dict into DenseNet121: {exc}"
        ) from exc

    model.to(target_device)
    model.eval()

    return LoadedModelBundle(
        model=model,
        checkpoint_path=resolved_path,
        device=target_device,
        model_name=str(checkpoint["model_name"]),
        tag=str(checkpoint["tag"]),
        best_val_f1=float(checkpoint["best_val_f1"]),
        image_size=int(checkpoint["image_size"]),
        mean=mean,
        std=std,
    )
