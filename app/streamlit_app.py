import streamlit as st
import tensorflow as tf
import numpy as np
from pathlib import Path
import json
from PIL import Image
import os

# ---------------------------
# Auto-detect project root
# ---------------------------
# This gets the folder two levels above this file (project root)
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
CLASS_INDICES_PATH = BASE_DIR / "data" / "class_indices.json"

# Debug info (optional)
st.write(f"Current working directory: {os.getcwd()}")
st.write(f"Looking for models in: {MODEL_DIR}")

# ---------------------------
# Find the first .h5 file
# ---------------------------
h5_files = list(MODEL_DIR.glob("*.h5"))
if not h5_files:
    st.error("No .h5 model found in models/. Please train a model first.")
    st.stop()

# Pick the newest .h5 file by modification time
MODEL_PATH = max(h5_files, key=os.path.getmtime)
st.info(f"Loaded model: {MODEL_PATH.name}")

# ---------------------------
# Load model
# ---------------------------
model = tf.keras.models.load_model(MODEL_PATH)

# ---------------------------
# Load class names
# ---------------------------
if CLASS_INDICES_PATH.exists():
    with open(CLASS_INDICES_PATH, "r") as f:
        class_names = json.load(f)
else:
    st.error("class_indices.json not found. Please run data_preprocessing.py before training.")
    st.stop()

# ---------------------------
# Preprocess function
# ---------------------------
def preprocess_image(img, target_size):
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize(target_size)
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    return img_array

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("🐟 Fish Classification App")
st.write("Upload an image of a fish and the model will predict its species.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Predict"):
        processed_image = preprocess_image(image, target_size=(224, 224))
        prediction = model.predict(processed_image)
        predicted_class = class_names[np.argmax(prediction)]
        confidence = np.max(prediction)

        st.success(f"Predicted Class: {predicted_class}")
        st.write(f"Confidence: {confidence:.2f}")
