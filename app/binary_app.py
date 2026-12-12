import os
import sys
import tempfile
from pathlib import Path

import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.binary_classification.preprocessing import preprocess_image


# -------------------- CONFIGURATION --------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "binary_classification" / "best_binary_model.keras"

st.set_page_config(
    page_title="RetinaAI | DR Classifier",
    page_icon="👁️",
    layout="wide"
)


# -------------------- MODEL LOADING --------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


# -------------------- PAGE DESIGN --------------------

st.markdown("""
<style>
    .stApp {
        background-color: #101a17;
        color: #f2f2e9;
    }

    h1, h2, h3 {
        color: #e8eee8;
    }

    .subtitle {
        color: #a9b9ae;
        font-size: 16px;
    }

    .result-card {
        background-color: #1c2b25;
        padding: 25px;
        border-radius: 15px;
        border: 1px solid #35483d;
        margin-top: 15px;
    }

    .disclaimer {
        background-color: #2b2920;
        border-left: 4px solid #d5a84b;
        padding: 15px;
        border-radius: 8px;
        color: #e7dfc8;
        font-size: 13px;
    }

    div.stButton > button {
        background-color: #527d61;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 25px;
        font-weight: bold;
        width: 100%;
    }

    div.stButton > button:hover {
        background-color: #659574;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# -------------------- HEADER --------------------

st.title("👁️ RetinaAI")
st.markdown(
    '<p class="subtitle">AI-powered Diabetic Retinopathy Detection</p>',
    unsafe_allow_html=True
)

st.divider()

st.markdown(
    "Upload a retinal fundus image to classify it into one of two categories:"
)

col1, col2 = st.columns([1, 1], gap="large")


# -------------------- IMAGE UPLOAD --------------------

with col1:
    st.subheader("Upload Retinal Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg"],
        help="Upload a retinal fundus photograph."
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(
            image,
            caption="Uploaded retinal image",
            use_container_width=True
        )

        predict_button = st.button(
            "Analyze Retinal Image",
            type="primary"
        )
    else:
        st.info("Upload a retinal image to begin.")
        predict_button = False


# -------------------- PREDICTION --------------------

with col2:
    st.subheader("Prediction Results")

    if uploaded_file and predict_button:

        try:
            with st.spinner("Analyzing retinal image..."):

                model = load_model()

                image_bytes = uploaded_file.getvalue()
                suffix = Path(uploaded_file.name).suffix or ".png"

                with tempfile.NamedTemporaryFile(
                    suffix=suffix,
                    delete=False
                ) as temporary_file:
                    temporary_file.write(image_bytes)
                    temporary_path = temporary_file.name

                try:
                    processed_image = preprocess_image(temporary_path)
                finally:
                    if os.path.exists(temporary_path):
                        os.remove(temporary_path)

                input_image = np.expand_dims(
                    processed_image, axis=0
                )

                probability = float(
                    model.predict(input_image, verbose=0)[0][0]
                )

                dr_probability = probability
                no_dr_probability = 1.0 - probability

                if dr_probability >= 0.5:
                    prediction = "Diabetic Retinopathy (DR)"
                    confidence = dr_probability
                else:
                    prediction = "No Diabetic Retinopathy"
                    confidence = no_dr_probability

                st.session_state["binary_result"] = {
                    "prediction": prediction,
                    "confidence": confidence,
                    "dr_probability": dr_probability,
                    "no_dr_probability": no_dr_probability
                }

        except Exception as error:
            st.error(f"Prediction failed: {error}")

    # Display saved prediction
    result = st.session_state.get("binary_result")

    if result:
        st.markdown('<div class="result-card">', unsafe_allow_html=True)

        st.markdown("### Classification")

        st.markdown(
            f"## {result['prediction']}"
        )

        st.metric(
            "Prediction Confidence",
            f"{result['confidence']:.2%}"
        )

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("### Class Probabilities")

        st.write("No DR")
        st.progress(result["no_dr_probability"])
        st.write(f"{result['no_dr_probability']:.2%}")

        st.write("Diabetic Retinopathy")
        st.progress(result["dr_probability"])
        st.write(f"{result['dr_probability']:.2%}")

    else:
        st.info("Your prediction will appear here after analysis.")


# -------------------- MODEL INFORMATION --------------------

st.divider()

st.subheader("About This Model")

info1, info2, info3 = st.columns(3)

with info1:
    st.markdown("**Architecture**")
    st.write("Fully Connected ANN")

with info2:
    st.markdown("**Dataset**")
    st.write("APTOS 2019")

with info3:
    st.markdown("**Classification**")
    st.write("Binary — 2 Classes")

st.markdown("""
**Classes:**
- Class 0 — No Diabetic Retinopathy
- Class 1 — Diabetic Retinopathy

**Model architecture:** Flatten → Dense (128, ReLU) → Dense (1, Sigmoid)

<div class="disclaimer">
<strong>Academic Research Disclaimer:</strong> This application is an academic
machine-learning prototype developed for educational purposes. It is not
clinically validated and must not be used for medical diagnosis or treatment
decisions. Always consult a qualified eye-care professional.
</div>
""", unsafe_allow_html=True)

st.caption("RetinaAI | Diabetic Retinopathy Binary Classification")
