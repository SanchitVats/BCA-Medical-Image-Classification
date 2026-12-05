"""
app.py
Educational demo: upload an image, see the model's predicted category,
confidence, top-3 probabilities and a Grad-CAM overlay.

Run:  streamlit run app.py
Educational use only. Not a medical device.
"""

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from config import MODELS_DIR, DATASETS, IMG_SIZE, BACKBONES
from gradcam import (
    find_last_conv_layer, load_image, to_model_input,
    make_gradcam_heatmap, overlay_heatmap
)

DISCLAIMER = (
    "**Disclaimer:** This project is for educational and academic purposes only. "
    "It is not a medical device and does not provide medical diagnosis, advice, or "
    "treatment. Predictions and heatmaps may be inaccurate and must not be relied "
    "upon for health decisions. Always consult a qualified healthcare professional."
)
LOW_CONFIDENCE = 0.60

FRIENDLY_NAMES = {
    "xray": {"NORMAL": "Normal", "PNEUMONIA": "Pneumonia pattern"},
    "derma": {
        "akiec": "Actinic keratoses / intraepithelial carcinoma",
        "bcc": "Basal cell carcinoma",
        "bkl": "Benign keratosis-like lesions",
        "df": "Dermatofibroma",
        "mel": "Melanoma",
        "nv": "Melanocytic nevi",
        "vasc": "Vascular lesions",
    },
}

st.set_page_config(page_title="Explainable Medical Image Classification", layout="wide")
st.title("Explainable Medical Image Classification")
st.warning(DISCLAIMER)


@st.cache_resource
def load_model(path: str):
    return tf.keras.models.load_model(path, compile=False)


# models that actually exist on disk
available = {
    ds: [b for b in BACKBONES if (MODELS_DIR / f"{ds}_{b}.keras").exists()]
    for ds in DATASETS
}
available = {ds: bs for ds, bs in available.items() if bs}
if not available:
    st.error("No trained models found in the models folder. Run train_model.py first.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    dataset = st.selectbox("Dataset", list(available),
                           format_func=lambda k: DATASETS[k]["name"])
    backbone = st.selectbox("Model", available[dataset])
    st.caption("Educational demo. Results are not medical advice.")

classes = DATASETS[dataset]["classes"]
names = FRIENDLY_NAMES.get(dataset, {})
model = load_model(str(MODELS_DIR / f"{dataset}_{backbone}.keras"))

uploaded = st.file_uploader("Upload an image (JPG or PNG)", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("Upload a sample image from the public dataset to see the model's output.")
else:
    img = load_image(uploaded, IMG_SIZE)
    batch = to_model_input(img, backbone)
    heatmap, probs = make_gradcam_heatmap(batch, model, find_last_conv_layer(model))
    overlay = overlay_heatmap(img, heatmap)

    pred = int(np.argmax(probs))
    conf = float(probs[pred])
    label = names.get(classes[pred], classes[pred])

    left, right = st.columns(2)
    left.image(img, caption="Uploaded image", use_container_width=True)
    right.image(overlay, caption="Grad-CAM: regions that influenced the prediction",
                use_container_width=True)

    st.subheader(f"Model's predicted category: {label}")
    st.metric("Confidence", f"{conf:.1%}")
    if conf < LOW_CONFIDENCE:
        st.warning("Low confidence: this result is unreliable.")

    top = np.argsort(probs)[::-1][:3]
    st.table(pd.DataFrame({
        "Category": [names.get(classes[i], classes[i]) for i in top],
        "Probability": [f"{probs[i]:.1%}" for i in top],
    }))

    st.caption("Highlighted regions show what influenced the model. They are not "
               "clinical findings, and may reflect dataset artefacts rather than "
               "meaningful features.")

st.divider()
st.markdown(DISCLAIMER)