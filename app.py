import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications import EfficientNetB1
from PIL import Image
import gdown
import os

# -----------------------------
# FIX SESSION (important)
# -----------------------------
tf.keras.backend.clear_session()

# -----------------------------
# CONFIG
# -----------------------------
MODEL_PATH = "model.keras"
FILE_ID = "1_o7TL35RYeIeyrbVdVf58LtClbzLznhw"

# -----------------------------
# DOWNLOAD MODEL
# -----------------------------
@st.cache_resource
def download_model():
    if not os.path.exists(MODEL_PATH):
        url = f"https://drive.google.com/uc?id={FILE_ID}"
        gdown.download(url, MODEL_PATH, quiet=False)
    return MODEL_PATH

# -----------------------------
# LOAD MODEL (ROBUST)
# -----------------------------
@st.cache_resource
def load_my_model():
    path = download_model()

    model = load_model(
        path,
        compile=False,
        safe_mode=False,
        custom_objects={
            "EfficientNetB1": EfficientNetB1
        }
    )

    return model

model = load_my_model()

# -----------------------------
# CLASS LABELS (FIXED)
# -----------------------------
class_dict = {
    'Healthy': 0,
    'Mosaic': 1,
    'RedRot': 2,
    'Rust': 3,
    'Yellow': 4
}

class_names = {v: k for k, v in class_dict.items()}

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Sugarcane Disease Detection", layout="centered")

st.title("🌿 Sugarcane Leaf Disease Detection")
st.write("Upload a sugarcane leaf image to classify disease")

uploaded_file = st.file_uploader("📤 Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display Image
    img = Image.open(uploaded_file).convert("RGB")
    img_resized = img.resize((224, 224))
    st.image(img_resized, caption="Uploaded Image", width=320)

    # Preprocess
    img_resized = img.resize((224, 224))
    img_array = image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    with st.spinner("🔍 Predicting..."):
        predictions = model.predict(img_array)

    pred_index = int(np.argmax(predictions))
    predicted_class = class_names[pred_index]
    confidence = float(np.max(predictions))

    # Output
    st.success(f"✅ Predicted Class: **{predicted_class}**")
    st.info(f"Confidence: {confidence:.4f}")

    # Probabilities
    st.subheader("📊 Class Probabilities")
    for i, prob in enumerate(predictions[0]):
        st.write(f"{class_names[i]}: {prob:.4f}")
