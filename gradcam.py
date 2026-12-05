"""
gradcam.py
Grad-CAM heatmaps for any backbone used in this project.
Educational use only; heatmaps are NOT clinical findings.
"""

import matplotlib
import numpy as np
import tensorflow as tf
from PIL import Image

from preprocessing import preprocess_array


def find_last_conv_layer(model) -> str:
    """Last layer that still outputs a 4D feature map (batch, h, w, channels)."""
    for layer in reversed(model.layers):
        try:
            shape = layer.output.shape
        except Exception:
            continue
        if len(shape) == 4:
            return layer.name
    raise ValueError("No convolutional feature-map layer found in the model.")


def load_image(path_or_file, img_size: int) -> np.ndarray:
    """Load any image as an RGB uint8 array of shape (img_size, img_size, 3).
    Grayscale X-rays are converted to 3 channels."""
    img = Image.open(path_or_file).convert("RGB").resize((img_size, img_size))
    return np.array(img, dtype="uint8")


def to_model_input(img_uint8: np.ndarray, backbone: str) -> np.ndarray:
    """uint8 image -> preprocessed batch of 1, matching training."""
    batch = img_uint8[None].astype("float32")
    return preprocess_array(batch, backbone)


def make_gradcam_heatmap(img_batch, model, layer_name=None, class_index=None):
    """Return (heatmap in [0,1], class probabilities)."""
    layer_name = layer_name or find_last_conv_layer(model)
    grad_model = tf.keras.models.Model(
        model.inputs, [model.get_layer(layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_batch, training=False)
        if class_index is None:
            class_index = int(tf.argmax(preds[0]))
        class_score = preds[:, class_index]

    grads = tape.gradient(class_score, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_out[0] * pooled, axis=-1)
    heatmap = tf.nn.relu(heatmap)
    peak = tf.reduce_max(heatmap)
    if float(peak) > 0:
        heatmap = heatmap / peak
    return heatmap.numpy(), preds.numpy()[0]


def overlay_heatmap(img_uint8: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4):
    """Blend a coloured heatmap onto the original (0-255) image."""
    h, w = img_uint8.shape[:2]
    resized = Image.fromarray(np.uint8(255 * heatmap)).resize((w, h), Image.BILINEAR)
    colored = matplotlib.colormaps["jet"](np.array(resized) / 255.0)[..., :3]
    colored = (colored * 255).astype("float32")
    blended = (1 - alpha) * img_uint8.astype("float32") + alpha * colored
    return np.clip(blended, 0, 255).astype("uint8")