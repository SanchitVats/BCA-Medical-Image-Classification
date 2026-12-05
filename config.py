"""
Central configuration for the Explainable Medical Image Classification project.
"""

from pathlib import Path
import random
import numpy as np
import tensorflow as tf

# -------------------- Paths --------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"
GRADCAM_DIR = LOGS_DIR / "gradcam"

for p in [DATA_DIR, MODELS_DIR, LOGS_DIR, GRADCAM_DIR,
          GRADCAM_DIR / "correct", GRADCAM_DIR / "incorrect"]:
    p.mkdir(parents=True, exist_ok=True)

# -------------------- Reproducibility --------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# -------------------- Dataset definitions --------------------
DATASETS = {
    "xray": {
        "name": "Chest X-ray Pneumonia",
        "classes": ["NORMAL", "PNEUMONIA"],
        "description": "Pediatric chest X-rays (NORMAL vs PNEUMONIA)"
    },
    "derma": {
        "name": "Dermatology (HAM10000-style)",
        "classes": ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"],
        "description": "Skin lesion images (7 diagnostic categories)"
    }
}

# -------------------- Training defaults --------------------
IMG_SIZE = 224
BATCH_SIZE = 16          # keep small for CPU
EPOCHS_STAGE1 = 8        # frozen base
EPOCHS_STAGE2 = 12       # fine-tuning
LEARNING_RATE_STAGE1 = 1e-3
LEARNING_RATE_STAGE2 = 1e-5
FINE_TUNE_LAYERS = 40    # unfreeze last N layers of backbone

# Supported backbones
BACKBONES = ["MobileNetV3Small", "EfficientNetB0", "ResNet50", "DenseNet121"]

# Confidence threshold for UI warning
CONFIDENCE_THRESHOLD = 0.60