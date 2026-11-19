"""Metadata-driven image preprocessing and inference."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from inference_backend.model_loader import LoadedModel


@dataclass(frozen=True)
class Prediction:
    prediction: int
    confidence: float
    model_version: str


def resolve_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Read inference settings without executing training transforms or custom code."""
    resolved = dict(metadata)
    preprocessing = metadata.get("preprocessing")
    if isinstance(preprocessing, dict):
        supported = {"channels", "image_size", "mean", "std", "interpolation", "train_transforms"}
        if preprocessing.keys() - supported:
            raise ValueError("Unsupported preprocessing settings")
        for key in supported - {"train_transforms"}:
            if key in preprocessing:
                if key in resolved and resolved[key] != preprocessing[key]:
                    raise ValueError(f"Conflicting preprocessing metadata: {key}")
                resolved[key] = preprocessing[key]
    elif preprocessing is not None and preprocessing != "mnist-v1":
        if not isinstance(preprocessing, (list, tuple)) or any(
            item not in {"Resize", "ToTensor", "Normalize"} for item in preprocessing
        ):
            raise ValueError("Unsupported preprocessing operations")
    return resolved


@dataclass(frozen=True)
class Preprocessing:
    height: int
    width: int
    channels: int
    mean: torch.Tensor
    std: torch.Tensor
    interpolation: Image.Resampling


def _dimensions(metadata: dict[str, Any], key: str, length: int) -> list[int]:
    value = metadata.get(key)
    if (
        not isinstance(value, (list, tuple))
        or len(value) != length
        or any(type(item) is not int or item <= 0 for item in value)
    ):
        raise ValueError(f"Metadata {key} must contain {length} positive integers")
    return list(value)


def _normalization(metadata: dict[str, Any], key: str, channels: int) -> torch.Tensor:
    value = metadata.get(key)
    values = value if isinstance(value, (list, tuple)) else [value]
    if len(values) not in (1, channels) or any(
        isinstance(item, bool)
        or not isinstance(item, (int, float))
        or not math.isfinite(item)
        or (key == "std" and item <= 0)
        for item in values
    ):
        raise ValueError(
            f"Metadata {key} must contain finite values for each channel"
            + (" with positive standard deviations" if key == "std" else "")
        )
    return torch.tensor(values, dtype=torch.float32).view(-1, 1, 1)


def preprocessing_settings(metadata: dict[str, Any]) -> Preprocessing:
    metadata = resolve_metadata(metadata)
    height, width = _dimensions(metadata, "image_size", 2)
    if "input_shape" in metadata:
        channels, shape_height, shape_width = _dimensions(metadata, "input_shape", 3)
        if [shape_height, shape_width] != [height, width]:
            raise ValueError("Metadata image_size must match input_shape height and width")
    else:
        lengths = [
            len(value)
            for key in ("mean", "std")
            if isinstance((value := metadata.get(key)), (list, tuple))
        ]
        channels = metadata.get("channels", max(lengths, default=1))
    if type(channels) is not int or channels not in (1, 3):
        raise ValueError("Metadata must specify 1 or 3 input channels")
    if "channels" in metadata and (
        type(metadata["channels"]) is not int or metadata["channels"] != channels
    ):
        raise ValueError("Metadata channels must match input_shape")
    mean = _normalization(metadata, "mean", channels)
    std = _normalization(metadata, "std", channels)
    filters = {
        "nearest": Image.Resampling.NEAREST,
        "bilinear": Image.Resampling.BILINEAR,
        "bicubic": Image.Resampling.BICUBIC,
        "lanczos": Image.Resampling.LANCZOS,
    }
    interpolation = metadata.get("interpolation", "bilinear")
    if not isinstance(interpolation, str) or interpolation not in filters:
        raise ValueError("Unsupported preprocessing interpolation")
    return Preprocessing(height, width, channels, mean, std, filters[interpolation])


def class_labels(metadata: dict[str, Any]) -> list[str | int]:
    labels = metadata.get("labels")
    if (
        not isinstance(labels, (list, tuple))
        or not labels
        or any(type(label) not in (str, int) or label == "" for label in labels)
        or len({str(label) for label in labels}) != len(labels)
    ):
        raise ValueError("Metadata labels must be a non-empty list of unique strings or integers")
    if "num_classes" in metadata and (
        type(metadata["num_classes"]) is not int or metadata["num_classes"] != len(labels)
    ):
        raise ValueError("Metadata num_classes must match labels")
    return list(labels)


def preprocess(image_path: Path, metadata: dict[str, Any]) -> torch.Tensor:
    spec = preprocessing_settings(metadata)
    with Image.open(image_path) as image:
        if image.format not in {"PNG", "JPEG"}:
            raise ValueError("Expected a PNG or JPEG image")
        resized = image.convert("L" if spec.channels == 1 else "RGB").resize(
            (spec.width, spec.height), spec.interpolation
        )
        pixels = np.asarray(resized, dtype=np.float32).copy() / 255.0
    if spec.channels == 1:
        pixels = pixels[:, :, np.newaxis]
    inputs = torch.from_numpy(pixels).permute(2, 0, 1)
    return ((inputs - spec.mean) / spec.std).unsqueeze(0)


def predict(model: LoadedModel, image_path: Path, metadata: dict[str, Any]) -> Prediction:
    classes = len(class_labels(metadata))
    return _predict_inputs(model, preprocess(image_path, metadata), classes)


def validate_model(model: LoadedModel) -> None:
    """Check the model contract before marking a prediction mode ready."""
    spec = preprocessing_settings(model.metadata)
    _predict_inputs(
        model,
        torch.zeros(1, spec.channels, spec.height, spec.width),
        len(class_labels(model.metadata)),
    )


def _predict_inputs(model: LoadedModel, inputs: torch.Tensor, classes: int) -> Prediction:
    inputs = inputs.to(model.device)
    model.network.eval()
    with torch.inference_mode():
        logits = model.network(inputs)
        if not isinstance(logits, torch.Tensor) or logits.shape != (1, classes):
            raise ValueError(f"Model must return one vector of {classes} class logits")
        if not bool(torch.isfinite(logits).all()):
            raise ValueError("Model returned non-finite logits")
        probabilities = torch.softmax(logits, dim=1)
        confidence, label = probabilities.max(dim=1)
    return Prediction(int(label.item()), float(confidence.item()), model.version)
