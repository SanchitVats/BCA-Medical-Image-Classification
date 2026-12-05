"""
preprocessing.py
Backbone-specific input preprocessing, shared by training, evaluation,
Grad-CAM and the web app. Inputs are RGB images with pixel values 0-255.

- MobileNetV3Small / EfficientNetB0: preprocessing is built into the model,
  so they expect raw 0-255 pixels (no rescaling here).
- ResNet50 / DenseNet121: need their own preprocess_input function.
"""

import numpy as np
from tensorflow.keras.applications.resnet50 import preprocess_input as _resnet_pre
from tensorflow.keras.applications.densenet import preprocess_input as _densenet_pre


def get_preprocessing(backbone_name: str):
    """Return the preprocessing function for a backbone, or None if built in."""
    name = backbone_name.lower()
    if name == "resnet50":
        return _resnet_pre
    if name == "densenet121":
        return _densenet_pre
    return None  # MobileNetV3Small, EfficientNetB0


def preprocess_array(x, backbone_name: str):
    """Preprocess a NumPy array of 0-255 pixels (for evaluate.py, Grad-CAM, app.py)."""
    x = np.asarray(x, dtype="float32").copy()
    fn = get_preprocessing(backbone_name)
    return fn(x) if fn else x