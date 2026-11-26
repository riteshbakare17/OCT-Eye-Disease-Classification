"""Grad-CAM: highlight image regions that influenced the model's decision.

How it works (simple version)
  1. Take the last convolutional feature map of the backbone (7x7 grid, 960 channels).
  2. Measure how much the chosen class score changes when each channel changes
     (the gradient), and average that per channel -> one importance weight per channel.
  3. Weighted sum of the channels -> a 7x7 map; keep positive values, scale 0-1,
     enlarge to the image size and colour it (red = more influential).

Limitations (say these in your viva!)
  * Low resolution (7x7), so the heat-map is blurry.
  * It shows where the MODEL looked, not where the disease is.
  * A confident model can still look at irrelevant regions.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from PIL import Image

import config
from utils import pil_to_model_input


class GradCamError(RuntimeError):
    """Grad-CAM could not be computed for this model/image."""


def compute_gradcam(model, batch: np.ndarray, class_index: int | None = None):
    """Return (heatmap 7x7 in [0,1], class_index used)."""
    backbone = model.get_layer(config.BACKBONE_NAME)
    dense = model.get_layer("predictions")
    gap = model.get_layer("gap")

    inputs = tf.convert_to_tensor(batch, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(inputs)                               # works even if backbone is frozen
        conv_maps = backbone(inputs, training=False)     # (1, 7, 7, 960): last conv features
        pooled = gap(conv_maps)
        # Use pre-softmax scores (logits): softmax saturates and kills gradients.
        logits = tf.matmul(pooled, dense.kernel) + dense.bias
        if class_index is None:
            class_index = int(tf.argmax(logits[0]))
        class_score = logits[:, class_index]
    grads = tape.gradient(class_score, conv_maps)
    if grads is None:
        raise GradCamError("Gradients could not be computed.")

    channel_weights = tf.reduce_mean(grads, axis=(1, 2))                  # (1, 960)
    cam = tf.reduce_sum(conv_maps * channel_weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam).numpy()
    peak = cam.max()
    if not np.isfinite(peak) or peak <= 0:
        raise GradCamError("Heat-map is empty (no positive evidence for this class).")
    return cam / peak, class_index


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a coloured heat-map over the original image; returns uint8 RGB."""
    import matplotlib
    width, height = image.size
    heat = Image.fromarray((heatmap * 255).astype(np.uint8)).resize((width, height), Image.BICUBIC)
    heat = np.asarray(heat).astype(np.float32) / 255.0
    colours = matplotlib.colormaps["jet"](heat)[..., :3]                  # (H, W, 3) in 0-1
    base = np.asarray(image.convert("RGB")).astype(np.float32) / 255.0
    blended = (1 - alpha) * base + alpha * colours
    return (np.clip(blended, 0, 1) * 255).astype(np.uint8)


def generate_gradcam(model, image: Image.Image, class_index: int | None = None) -> dict:
    """Full pipeline for one PIL image. Raises GradCamError on failure."""
    try:
        batch = pil_to_model_input(image)
        heatmap, used_class = compute_gradcam(model, batch, class_index)
        return {"overlay": overlay_heatmap(image, heatmap), "heatmap": heatmap,
                "class_index": used_class}
    except GradCamError:
        raise
    except Exception as exc:
        raise GradCamError(f"{type(exc).__name__}: {exc}") from exc


if __name__ == "__main__":
    import argparse
    from inference import load_model_and_metadata

    parser = argparse.ArgumentParser(description="Save a Grad-CAM overlay for one image.")
    parser.add_argument("image")
    parser.add_argument("--output", default=str(config.RESULTS_DIR / "gradcam_example.png"))
    args = parser.parse_args()
    loaded_model, _ = load_model_and_metadata()
    picture = Image.open(args.image).convert("RGB")
    result = generate_gradcam(loaded_model, picture)
    Image.fromarray(result["overlay"]).save(args.output)
    print("Saved", args.output)
