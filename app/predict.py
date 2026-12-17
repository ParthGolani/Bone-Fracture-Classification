"""Image preprocessing and fracture prediction for the DenseNet121 model."""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO, Sequence

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

from app.model_loader import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MEAN,
    DEFAULT_STD,
    LoadedModelBundle,
    load_selected_model,
)

CLASS_LABELS: dict[int, str] = {
    0: "Non-fractured",
    1: "Fractured",
}
CLASSIFICATION_THRESHOLD = 0.5
RESEARCH_DISCLAIMER = (
    "Research prototype only. Not intended for clinical diagnosis or medical decision-making."
)


class InvalidImageError(ValueError):
    """Raised when an input image cannot be opened, decoded, or preprocessed."""


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output for a single X-ray image."""

    predicted_class: int
    fracture_probability: float
    non_fracture_probability: float
    prediction_label: str
    threshold: float = CLASSIFICATION_THRESHOLD
    disclaimer: str = RESEARCH_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """Return the prediction result as a plain dictionary."""
        return asdict(self)


def build_eval_transform(
    image_size: int = DEFAULT_IMAGE_SIZE,
    mean: Sequence[float] = DEFAULT_MEAN,
    std: Sequence[float] = DEFAULT_STD,
) -> transforms.Compose:
    """Build the exact evaluation preprocessing pipeline for DenseNet121.

    Steps match Colab evaluation:
      1. Resize to (224, 224)
      2. Convert to float tensor in [0.0, 1.0]
      3. Normalize with ImageNet mean and standard deviation
    """
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def _decode_pil_image(source: Any) -> Image.Image:
    """Open and fully decode a PIL image, converting to RGB."""
    try:
        with Image.open(source) as img:
            img.load()
            img = ImageOps.exif_transpose(img)
            rgb_image = img.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidImageError(f"Invalid or corrupted image input: {exc}") from exc

    width, height = rgb_image.size
    if width <= 0 or height <= 0:
        raise InvalidImageError(f"Image has invalid dimensions: {width}x{height}.")
    return rgb_image


def load_rgb_image(
    image_source: str | Path | bytes | bytearray | BinaryIO | Image.Image,
) -> Image.Image:
    """Load an image from a path, bytes, stream, or PIL Image and convert to RGB.

    Args:
        image_source: File path, raw image bytes, readable binary stream, or PIL Image.

    Returns:
        Decoded PIL Image in RGB mode.

    Raises:
        InvalidImageError: If the source is missing, unreadable, empty, or not an image.
    """
    if isinstance(image_source, Image.Image):
        try:
            rgb_image = image_source.convert("RGB")
        except Exception as exc:
            raise InvalidImageError(f"Failed to convert PIL image to RGB: {exc}") from exc
        width, height = rgb_image.size
        if width <= 0 or height <= 0:
            raise InvalidImageError(f"Image has invalid dimensions: {width}x{height}.")
        return rgb_image

    if isinstance(image_source, (str, Path)):
        path = Path(image_source)
        if not path.exists():
            raise InvalidImageError(f"Image file does not exist: '{path}'.")
        if not path.is_file():
            raise InvalidImageError(f"Image path is not a file: '{path}'.")
        if path.stat().st_size == 0:
            raise InvalidImageError(f"Image file is empty: '{path}'.")
        return _decode_pil_image(path)

    if isinstance(image_source, (bytes, bytearray)):
        if len(image_source) == 0:
            raise InvalidImageError("Image byte payload is empty.")
        return _decode_pil_image(io.BytesIO(image_source))

    if hasattr(image_source, "read"):
        raw_bytes = image_source.read()
        if not raw_bytes:
            raise InvalidImageError("Image stream is empty.")
        return _decode_pil_image(io.BytesIO(raw_bytes))

    raise InvalidImageError(
        f"Unsupported image source type: {type(image_source).__name__}."
    )


def preprocess_image(
    image_source: str | Path | bytes | bytearray | BinaryIO | Image.Image,
    image_size: int = DEFAULT_IMAGE_SIZE,
    mean: Sequence[float] = DEFAULT_MEAN,
    std: Sequence[float] = DEFAULT_STD,
) -> tuple[Image.Image, torch.Tensor]:
    """Load, convert to RGB, resize, tensorize, and normalize an X-ray image.

    Returns:
        Tuple of `(rgb_image, input_tensor)` where `input_tensor` has shape
        `(1, 3, image_size, image_size)`.
    """
    rgb_image = load_rgb_image(image_source)
    transform = build_eval_transform(image_size=image_size, mean=mean, std=std)
    tensor = transform(rgb_image).unsqueeze(0)
    return rgb_image, tensor


def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError(f"Classification threshold must be numeric, got {threshold!r}.")
    value = float(threshold)
    if not 0.0 <= value <= 1.0:
        raise ValueError(
            f"Classification threshold must be between 0.0 and 1.0, got {value}."
        )
    return value


def predict_from_tensor(
    bundle: LoadedModelBundle,
    input_tensor: torch.Tensor,
    threshold: float = CLASSIFICATION_THRESHOLD,
) -> PredictionResult:
    """Run inference on a preprocessed tensor of shape (1, 3, H, W)."""
    valid_threshold = _validate_threshold(threshold)
    if input_tensor.ndim != 4 or input_tensor.shape[0] != 1 or input_tensor.shape[1] != 3:
        raise ValueError(
            f"Expected input tensor shape (1, 3, H, W), got {tuple(input_tensor.shape)}."
        )

    bundle.model.eval()
    with torch.no_grad():
        logits = bundle.model(input_tensor.to(bundle.device))
        probabilities = torch.softmax(logits, dim=1)[0]

    non_fracture_prob = float(probabilities[0].item())
    fracture_prob = float(probabilities[1].item())
    predicted_class = 1 if fracture_prob >= valid_threshold else 0
    prediction_label = CLASS_LABELS[predicted_class]

    return PredictionResult(
        predicted_class=predicted_class,
        fracture_probability=fracture_prob,
        non_fracture_probability=non_fracture_prob,
        prediction_label=prediction_label,
        threshold=valid_threshold,
    )


def predict_image(
    image_source: str | Path | bytes | bytearray | BinaryIO | Image.Image,
    bundle: LoadedModelBundle | None = None,
    threshold: float = CLASSIFICATION_THRESHOLD,
) -> dict[str, Any]:
    """Preprocess an X-ray image and return fracture prediction results."""
    model_bundle = bundle if bundle is not None else load_selected_model()
    _, input_tensor = preprocess_image(
        image_source=image_source,
        image_size=model_bundle.image_size,
        mean=model_bundle.mean,
        std=model_bundle.std,
    )
    result = predict_from_tensor(
        bundle=model_bundle,
        input_tensor=input_tensor,
        threshold=threshold,
    )
    return result.to_dict()
