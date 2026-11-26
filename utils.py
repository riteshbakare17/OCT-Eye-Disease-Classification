"""Shared helpers: reproducibility, image preprocessing, dataset pipeline, JSON I/O.

IMPORTANT DESIGN RULE
---------------------
Training, evaluation and the web app all go through `resize_image()` below.
The network itself contains MobileNetV3's built-in rescaling layer, so images
are fed as RAW 0-255 float RGB pixels everywhere. Nothing else normalises them.
"""
from __future__ import annotations

import json
import os
import platform
import random
from pathlib import Path

import numpy as np
import tensorflow as tf

import config

AUTOTUNE = tf.data.AUTOTUNE


# --------------------------------------------------------------------------
# Reproducibility / environment
# --------------------------------------------------------------------------
def set_seed(seed: int = config.SEED) -> None:
    """Seed Python, NumPy and TensorFlow (full GPU determinism is not guaranteed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def get_environment_info() -> dict:
    """Library versions, stored with the model so results can be traced later."""
    try:
        import keras  # Keras 3 ships as a separate package
        keras_version = keras.__version__
    except Exception:  # pragma: no cover
        keras_version = "unknown"
    return {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "keras": keras_version,
        "platform": platform.platform(),
        "gpu_devices": [d.name for d in tf.config.list_physical_devices("GPU")],
    }


# JSON helpers live in utils_io.py (TensorFlow-free); re-exported here.
from utils_io import load_json, save_json  # noqa: E402,F401


# --------------------------------------------------------------------------
# Image preprocessing (single source of truth)
# --------------------------------------------------------------------------
def resize_image(image):
    """Cast to float32 and bilinear-resize to config.IMAGE_SIZE. Range stays 0-255."""
    image = tf.cast(image, tf.float32)
    return tf.image.resize(image, config.IMAGE_SIZE, method="bilinear")


def load_image_file(path):
    """TensorFlow op: read an image file -> RGB -> resized float tensor (H, W, 3)."""
    data = tf.io.read_file(path)
    image = tf.io.decode_image(data, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    return resize_image(image)


def pil_to_model_input(pil_image) -> np.ndarray:
    """Convert a PIL image into a (1, 224, 224, 3) float32 batch for the model."""
    rgb = np.asarray(pil_image.convert("RGB"))
    tensor = resize_image(rgb)
    return tf.expand_dims(tensor, 0).numpy()


# --------------------------------------------------------------------------
# Dataset pipeline
# --------------------------------------------------------------------------
def list_images(split_dir, class_names=config.CLASS_NAMES, max_per_class=None,
                seed: int = config.SEED):
    """Collect image paths and integer labels for one split (train/val/test).

    Labels follow the order of `class_names`, so the mapping is explicit rather
    than inferred. `max_per_class` takes a reproducible random subset (used for
    quick CPU runs).
    """
    rng = random.Random(seed)
    paths, labels = [], []
    for index, name in enumerate(class_names):
        folder = Path(split_dir) / name
        if not folder.is_dir():
            continue
        files = sorted(p for p in folder.iterdir()
                       if p.is_file() and p.suffix.lower() in config.ALLOWED_EXTENSIONS)
        if max_per_class and len(files) > max_per_class:
            files = sorted(rng.sample(files, max_per_class))
        paths.extend(str(p) for p in files)
        labels.extend([index] * len(files))
    return paths, labels


def compute_class_weights(labels, num_classes: int = config.NUM_CLASSES):
    """'Balanced' class weights: total / (num_classes * count_of_class).

    Rare classes get weights > 1, common classes < 1, so every class contributes
    about equally to the loss. Returns (counts, weights_dict).
    """
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes)
    total = counts.sum()
    weights = {i: (float(total / (num_classes * c)) if c > 0 else 1.0)
               for i, c in enumerate(counts)}
    return counts.tolist(), weights


def build_augmentation():
    """Mild, training-only augmentation that keeps retinal layers anatomically valid.

    Small rotation (~5 degrees), small shifts, small zoom and slight contrast
    change. No vertical flips and no strong distortions, because the order of
    retinal layers (top to bottom) is clinically meaningful.
    """
    layers = tf.keras.layers
    return tf.keras.Sequential([
        layers.RandomRotation(0.014, fill_mode="nearest", seed=config.SEED),
        layers.RandomTranslation(0.05, 0.05, fill_mode="nearest", seed=config.SEED),
        layers.RandomZoom(0.1, fill_mode="nearest", seed=config.SEED),
        layers.RandomContrast(0.1, seed=config.SEED),
    ], name="augmentation")


def make_dataset(paths, labels, batch_size: int = config.BATCH_SIZE,
                 training: bool = False, augment: bool = False,
                 class_weights: dict | None = None):
    """Build a tf.data pipeline of (images, integer_labels[, sample_weights]).

    - training=True shuffles every epoch.
    - augment=True applies augmentation (use ONLY for the training set).
    - class_weights adds a per-sample weight so rare classes count more.
    - Unreadable files are skipped (run validate_dataset.py to find them).
    """
    ds = tf.data.Dataset.from_tensor_slices((list(paths), np.asarray(labels, dtype=np.int32)))
    if training:
        ds = ds.shuffle(len(paths), seed=config.SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: (load_image_file(p), y), num_parallel_calls=AUTOTUNE)
    ds = ds.ignore_errors()
    ds = ds.batch(batch_size)
    if augment:
        augmenter = build_augmentation()
        ds = ds.map(lambda x, y: (augmenter(x, training=True), y),
                    num_parallel_calls=AUTOTUNE)
    if class_weights:
        table = tf.constant([class_weights[i] for i in range(config.NUM_CLASSES)],
                            dtype=tf.float32)
        ds = ds.map(lambda x, y: (x, y, tf.gather(table, y)),
                    num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)
