"""One inference pipeline shared by the web app, notebooks and evaluation script.

Functions
  load_model_and_metadata()   load + verify the trained model
  validate_uploaded_image()   strict checks on uploaded bytes (no temp files needed)
  predict()                   preprocess -> model -> probabilities
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

import config
from utils import pil_to_model_input
from utils_io import load_json


class ModelNotFoundError(FileNotFoundError):
    """The trained model file does not exist yet."""


class IncompatibleModelError(RuntimeError):
    """The model file exists but does not match what this code expects."""


class InvalidImageError(ValueError):
    """The uploaded file is not an acceptable OCT image."""


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------
def load_model_and_metadata(models_dir=config.MODELS_DIR):
    """Load the Keras model and its metadata, verifying that they are compatible."""
    import tensorflow as tf

    models_dir = Path(models_dir)
    model_path = models_dir / config.MODEL_FILENAME
    meta_path = models_dir / config.METADATA_FILENAME

    if not model_path.is_file():
        raise ModelNotFoundError(
            f"Trained model not found at '{model_path}'. Train it first with "
            "'python train_model.py' (see README.md), then restart the app."
        )
    metadata = load_json(meta_path)
    if metadata is None:
        raise IncompatibleModelError(
            f"'{meta_path.name}' is missing or unreadable. It is created by train_model.py "
            "and holds the class order. Retrain, or copy it next to the model file."
        )
    if metadata.get("class_names") != config.CLASS_NAMES:
        raise IncompatibleModelError(
            f"Class order in metadata {metadata.get('class_names')} does not match "
            f"config.CLASS_NAMES {config.CLASS_NAMES}. Using it would label predictions wrongly."
        )
    try:
        model = tf.keras.models.load_model(model_path, compile=False)
    except Exception as exc:  # version mismatch, corrupt file, ...
        trained_with = metadata.get("environment", {})
        raise IncompatibleModelError(
            f"Could not load the model ({type(exc).__name__}: {exc}). It was trained with "
            f"TensorFlow {trained_with.get('tensorflow', '?')} / Keras "
            f"{trained_with.get('keras', '?')}; you are running TensorFlow {tf.__version__}. "
            "Install the versions in requirements.txt or retrain."
        ) from exc

    if tuple(model.input_shape[1:]) != tuple(config.INPUT_SHAPE):
        raise IncompatibleModelError(
            f"Model expects input {model.input_shape[1:]}, code uses {config.INPUT_SHAPE}.")
    if model.output_shape[-1] != config.NUM_CLASSES:
        raise IncompatibleModelError(
            f"Model has {model.output_shape[-1]} outputs, expected {config.NUM_CLASSES}.")
    try:
        model.get_layer(config.BACKBONE_NAME)
    except ValueError as exc:
        raise IncompatibleModelError(
            f"Layer '{config.BACKBONE_NAME}' not found; this is not a model produced by "
            "train_model.py.") from exc
    return model, metadata


# --------------------------------------------------------------------------
# Upload validation
# --------------------------------------------------------------------------
_EXPECTED_FORMAT = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}


def validate_uploaded_image(file_bytes: bytes, filename: str) -> Image.Image:
    """Return an RGB PIL image or raise InvalidImageError with a clear message."""
    extension = Path(filename).suffix.lower()
    if extension not in config.ALLOWED_EXTENSIONS:
        raise InvalidImageError(
            f"Unsupported file type '{extension or 'none'}'. Allowed: "
            f"{', '.join(config.ALLOWED_EXTENSIONS)}.")
    if len(file_bytes) == 0:
        raise InvalidImageError("The uploaded file is empty.")
    if len(file_bytes) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise InvalidImageError(f"File is larger than {config.MAX_UPLOAD_MB} MB.")
    try:
        probe = Image.open(io.BytesIO(file_bytes))
        probe.verify()                       # detects truncated / corrupt data
        image = Image.open(io.BytesIO(file_bytes))
        image.load()
    except Exception as exc:
        raise InvalidImageError("The file could not be read as an image.") from exc
    if image.format != _EXPECTED_FORMAT[extension]:
        raise InvalidImageError(
            f"File extension '{extension}' does not match the real image format "
            f"({image.format}).")
    width, height = image.size
    if min(width, height) < config.MIN_IMAGE_SIDE:
        raise InvalidImageError(
            f"Image is too small ({width}x{height}); minimum side is {config.MIN_IMAGE_SIDE}px.")
    return image.convert("RGB")


def colour_warning(image: Image.Image, threshold: float = 12.0) -> str | None:
    """OCT B-scans are grayscale. Warn if the picture is clearly coloured.

    The classifier ALWAYS outputs one of four classes, even for a photo of a
    cat, so this simple check helps users notice an obviously wrong input.
    """
    small = np.asarray(image.resize((64, 64))).astype(np.float32)
    channel_difference = (np.abs(small[..., 0] - small[..., 1]).mean()
                          + np.abs(small[..., 1] - small[..., 2]).mean()) / 2
    if channel_difference > threshold:
        return ("This image is clearly coloured. Retinal OCT scans are normally grayscale, "
                "so the prediction is probably meaningless.")
    return None


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
def predict(model, metadata: dict, image: Image.Image) -> dict:
    """Run the model on one PIL image and return a plain dictionary."""
    batch = pil_to_model_input(image)                      # (1, 224, 224, 3), 0-255
    probabilities = np.asarray(model(batch, training=False))[0]
    class_names = metadata["class_names"]
    best = int(np.argmax(probabilities))
    return {
        "predicted_index": best,
        "predicted_class": class_names[best],
        "confidence": float(probabilities[best]),
        "probabilities": {name: float(p) for name, p in zip(class_names, probabilities)},
    }
