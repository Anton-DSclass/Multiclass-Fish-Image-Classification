# =========================
# Streamlit Fish Classifier
# =========================

import streamlit as st
from pathlib import Path
from PIL import Image
import numpy as np
import tensorflow as tf
import json

# =========================
# CONFIG
# =========================
st.set_page_config(page_title="Fish Classifier", layout="centered")
IMG_SIZE = 224

ROOT = Path(r"C:\Users\ANTON\Documents\VS Code\Project-05")
ARTIFACTS = ROOT / "fish_artifacts"
MODEL_PATH = ARTIFACTS / "final_fish_model.keras"
CLASS_INDEX_PATH = ARTIFACTS / "class_indices.json"

# =========================
# LOAD MODEL & CLASS NAMES
# =========================
@st.cache_data(show_spinner=True)
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

@st.cache_data(show_spinner=True)
def load_class_names():
    with open(CLASS_INDEX_PATH, "r") as f:
        class_dict = json.load(f)
    # keys are str, convert to list sorted by index
    class_names = [class_dict[str(i)] for i in range(len(class_dict))]
    return class_names

model = load_model()
class_names = load_class_names()

# =========================
# IMAGE PREPROCESS
# =========================
def preprocess_image(img: Image.Image):
    img = img.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)
    return img_array

# =========================
# STREAMLIT UI
# =========================
#st.title("🐟 Fish Species Classifier")
st.markdown("""
<style>
.fish-title {
    font-size: 64px;
    font-weight: 900;
    text-align: center;
    letter-spacing: 2px;
    margin-bottom: 10px;

    /* Gradient text */
    background: linear-gradient(
        90deg,
        #004e64,
        #00a5cf,
        #00f5d4
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;

    /* Stroke + glow */
    text-shadow:
        2px 2px 6px rgba(0, 60, 80, 0.35),
        0 0 18px rgba(0, 200, 255, 0.25);
}

.fish-subtitle {
    text-align: center;
    font-size: 18px;
    font-weight: 500;
    color: #004b5a;
    margin-bottom: 30px;
}
</style>

<div class="fish-title">🐟 Fish Species Classifier</div>
<div class="fish-subtitle">
AI-powered deep learning model for fish species identification
</div>
""", unsafe_allow_html=True)

st.write("Upload an image of a fish and the model will predict its species.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("🔍 Predict"):
        st.write("✅ Image uploaded successfully")
        img_tensor = preprocess_image(image)
        st.write("Shape after preprocessing:", img_tensor.shape)

        preds = model.predict(img_tensor)
        st.write("Raw predictions:", preds)

        pred_index = int(np.argmax(preds[0]))
        confidence = float(np.max(preds[0]) * 100)
        pred_class = class_names[pred_index]

        st.success(f"Prediction: {pred_class}")
        st.info(f"Confidence: {confidence:.2f}%")

# =========================
# BACKGROUND WATER EFFECT
# =========================

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(
                circle at top,
                rgba(0, 180, 220, 0.35),
                rgba(0, 60, 100, 0.75)
            ),
            linear-gradient(
                to bottom,
                rgba(0, 120, 180, 0.35),
                rgba(0, 30, 60, 0.85)
            ),
            url("water_fish_bg.png");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# =========================
# STROKE FOR BUTTONS & BOXES
# =========================

st.markdown("""
<style>

/* Buttons */
.stButton > button {
    border: 2px solid #0aa2c0;
    border-radius: 10px;
    background-color: rgba(0, 170, 200, 0.15);
    color: #003b44;
    font-weight: 600;
}

/* Button hover */
.stButton > button:hover {
    border-color: #00c6ff;
    background-color: rgba(0, 198, 255, 0.25);
}

/* File uploader */
div[data-testid="stFileUploader"] {
    border: 2px solid #0aa2c0;
    border-radius: 12px;
    padding: 10px;
    background-color: rgba(255, 255, 255, 0.6);
}

/* Input boxes, select boxes */
div[data-baseweb="input"],
div[data-baseweb="select"] {
    border: 2px solid #0aa2c0;
    border-radius: 8px;
    background-color: rgba(255, 255, 255, 0.7);
}

/* Sliders */
div[data-baseweb="slider"] > div {
    border: 2px solid #0aa2c0;
    border-radius: 8px;
    padding: 5px;
}

/* Text inside widgets */
label, p {
    font-weight: 500;
    color: #003b44;
}

</style>
""", unsafe_allow_html=True)

