
import json
import sys
from pathlib import Path
from io import BytesIO
from datetime import datetime

import streamlit as st
import tensorflow as tf
import pandas as pd
from PIL import Image

# Make the project root available for imports
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.predict import predict_improved_image, CLASS_NAMES


# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="RetinaAI | Diabetic Retinopathy Analysis",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = ROOT / "models" / "improved_resnet50.keras"
DATASET_PATH = Path.home() / ".cache/kagglehub/competitions/aptos2019-blindness-detection"
CSV_PATH = DATASET_PATH / "train.csv"
CONFUSION_MATRIX_PATH = ROOT / "figures" / "confusion_matrix_improved_resnet50.png"
RESULTS_PATH = ROOT / "reports" / "improved_resnet50_results.json"

SEVERITY = {
    0: {
        "name": "No DR",
        "description": "No visible signs of diabetic retinopathy.",
        "action": "No retinopathy detected by the model."
    },
    1: {
        "name": "Mild",
        "description": "Mild non-proliferative diabetic retinopathy.",
        "action": "Early retinal changes may be present."
    },
    2: {
        "name": "Moderate",
        "description": "Moderate non-proliferative diabetic retinopathy.",
        "action": "Retinal changes may require professional assessment."
    },
    3: {
        "name": "Severe",
        "description": "Severe non-proliferative diabetic retinopathy.",
        "action": "Advanced retinal changes may be present."
    },
    4: {
        "name": "Proliferative DR",
        "description": "Proliferative diabetic retinopathy.",
        "action": "Potentially advanced disease requires urgent professional assessment."
    }
}


def load_evaluation_results():
    """Load verified test-set metrics and validation multipliers from report JSON."""
    default_metrics = {
        "Accuracy": 83.64,
        "Macro Precision": 69.49,
        "Macro Recall": 67.32,
        "Macro F1-score": 68.28,
    }
    default_qwk = 0.9098
    default_multipliers = [0.5618, 0.5618, 1.4607, 1.2921, 1.1236]
    default_per_class = pd.DataFrame({
        "Class": CLASS_NAMES,
        "Precision": [0.98, 0.67, 0.76, 0.40, 0.67],
        "Recall": [0.99, 0.59, 0.81, 0.34, 0.64],
        "F1-score": [0.98, 0.63, 0.78, 0.37, 0.65],
        "Support": [271, 56, 150, 29, 44],
    })

    if not RESULTS_PATH.exists():
        return default_metrics, default_qwk, default_multipliers, default_per_class

    data = json.loads(RESULTS_PATH.read_text())
    best = data.get("tta_4x_calibrated", {})
    metrics = {
        "Accuracy": float(best.get("accuracy", default_metrics["Accuracy"])),
        "Macro Precision": float(best.get("macro_precision", default_metrics["Macro Precision"])),
        "Macro Recall": float(best.get("macro_recall", default_metrics["Macro Recall"])),
        "Macro F1-score": float(best.get("macro_f1", default_metrics["Macro F1-score"])),
    }
    qwk = float(best.get("qwk", default_qwk))
    multipliers = data.get("validation_multipliers", default_multipliers)

    report = data.get("classification_report", {})
    if all(name in report for name in CLASS_NAMES):
        per_class = pd.DataFrame({
            "Class": CLASS_NAMES,
            "Precision": [report[name]["precision"] for name in CLASS_NAMES],
            "Recall": [report[name]["recall"] for name in CLASS_NAMES],
            "F1-score": [report[name]["f1-score"] for name in CLASS_NAMES],
            "Support": [int(report[name]["support"]) for name in CLASS_NAMES],
        })
    else:
        per_class = default_per_class

    return metrics, qwk, multipliers, per_class


METRICS, QWK_SCORE, CLASS_MULTIPLIERS, PER_CLASS_RESULTS = load_evaluation_results()


# =========================================================
# CUSTOM DESIGN
# =========================================================

st.markdown("""
<style>
    .stApp {
        background: #F4F6F3;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    [data-testid="stSidebar"] {
        background: #153B35;
    }

    [data-testid="stSidebar"] * {
        color: #F5F7F4 !important;
    }

    .hero {
        background: linear-gradient(120deg, #153B35, #28695A);
        padding: 38px;
        border-radius: 18px;
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 42px;
        margin-bottom: 8px;
    }

    .hero p {
        color: #D9E9E2;
        font-size: 17px;
    }

    .section-heading {
        color: #173F38;
        font-size: 25px;
        font-weight: 700;
        margin-top: 24px;
        margin-bottom: 14px;
    }

    .info-card {
        background: white;
        border: 1px solid #E1E9E3;
        border-radius: 15px;
        padding: 22px;
        min-height: 140px;
    }

    .info-card h3 {
        color: #245B50;
        font-size: 18px;
    }

    .info-card p {
        color: #68766F;
        font-size: 14px;
    }

    .result-card {
        background: white;
        border: 1px solid #DCE7DF;
        border-radius: 16px;
        padding: 24px;
    }

    .small-muted {
        color: #718078;
        font-size: 13px;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #E1E9E3;
        border-radius: 14px;
        padding: 16px;
    }

    .stButton button {
        border-radius: 10px;
        min-height: 45px;
        font-weight: 600;
    }

    .footer {
        color: #718078;
        text-align: center;
        padding: 25px 0 10px 0;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# MODEL AND DATASET HELPERS
# =========================================================

@st.cache_resource
def load_prediction_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_dataset_labels():
    if not CSV_PATH.exists():
        return {}

    df = pd.read_csv(CSV_PATH)

    return dict(zip(
        df["id_code"].astype(str),
        df["diagnosis"].astype(int)
    ))


def get_reference_label(filename):
    """Look up the original APTOS label using the image filename."""
    try:
        labels = load_dataset_labels()
        image_id = Path(filename).stem

        if image_id in labels:
            grade = labels[image_id]
            return grade, CLASS_NAMES[grade]

    except Exception:
        pass

    return None, None


def create_prediction_report(filename, predicted_class, probabilities,
                             reference_grade=None):
    confidence = float(probabilities[predicted_class]) * 100

    lines = [
        "RETINAAI - PREDICTION REPORT",
        "=" * 42,
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Image: {filename}",
        "",
        "MODEL PREDICTION",
        "-" * 42,
        f"Predicted grade: {predicted_class}",
        f"Predicted class: {CLASS_NAMES[predicted_class]}",
        f"Model confidence: {confidence:.2f}%",
        "",
        "CLASS PROBABILITIES",
        "-" * 42
    ]

    for i, name in enumerate(CLASS_NAMES):
        lines.append(f"Grade {i} - {name}: {probabilities[i] * 100:.2f}%")

    lines += ["", "DATASET REFERENCE"]

    if reference_grade is not None:
        lines.append(f"APTOS ground-truth grade: {reference_grade}")
        lines.append(f"APTOS ground-truth class: {CLASS_NAMES[reference_grade]}")
        lines.append(
            "Prediction matches reference: "
            + ("YES" if predicted_class == reference_grade else "NO")
        )
    else:
        lines.append("No matching APTOS reference label found.")

    lines += [
        "",
        "IMPORTANT DISCLAIMER",
        "-" * 42,
        "This is an academic research prototype.",
        "It is not clinically validated and must not be used",
        "for diagnosis or treatment decisions.",
        "Consult a qualified eye-care professional."
    ]

    return "\n".join(lines)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("# 👁️ RetinaAI")
    st.caption("DIABETIC RETINOPATHY ANALYSIS")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Image Prediction",
            "Model Performance",
            "Dataset",
            "Model Information",
            "About"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("MODEL")
    st.markdown("**ResNet50 Fine-tuned**")
    st.markdown("APTOS 2019 Dataset")
    st.markdown("5 Severity Classes")

    st.divider()
    st.caption("Academic Research Prototype")


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>RetinaAI</h1>
        <p>Intelligent Diabetic Retinopathy Severity Prediction</p>
        <p>
            An academic deep learning application that analyses
            retinal fundus images using a fine-tuned ResNet50 model.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Model Performance</div>',
        unsafe_allow_html=True
    )

    cols = st.columns(4)

    for col, (name, value) in zip(cols, METRICS.items()):
        col.metric(name, f"{value:.2f}%")

    st.markdown(
        '<div class="section-heading">Project Overview</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="info-card">
            <h3>🧠 Deep Learning</h3>
            <p>ResNet50 transfer learning with ImageNet pretrained weights
            and fine-tuning of the final convolutional stage.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
            <h3>🖼️ Retinal Imaging</h3>
            <p>APTOS 2019 Blindness Detection dataset containing
            3,662 labelled retinal fundus images.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="info-card">
            <h3>⚡ Five-Class Prediction</h3>
            <p>Classification into five diabetic retinopathy
            severity grades, from No DR to Proliferative DR.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Severity Classification</div>',
        unsafe_allow_html=True
    )

    cols = st.columns(5)

    for grade, col in enumerate(cols):
        with col:
            st.markdown(f"**Grade {grade}**")
            st.markdown(f"### {CLASS_NAMES[grade]}")
            st.caption(SEVERITY[grade]["description"])

    st.info(
        "RetinaAI is an academic prototype, not a medical diagnostic "
        "system. Predictions require professional clinical assessment."
    )


# =========================================================
# IMAGE PREDICTION
# =========================================================

elif page == "Image Prediction":

    st.title("🔬 Retinal Image Analysis")
    st.write(
        "Upload a retinal fundus photograph to generate a "
        "five-class severity prediction."
    )

    uploaded_file = st.file_uploader(
        "Choose a retinal fundus image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        try:
            image = Image.open(BytesIO(image_bytes)).convert("RGB")

            left, right = st.columns([1.15, 1])

            with left:
                st.subheader("Uploaded Retinal Image")
                st.image(
                    image,
                    use_container_width=True
                )

            with right:
                st.subheader("Image Details")
                st.write(f"**Filename:** {uploaded_file.name}")
                st.write(f"**Dimensions:** {image.width} × {image.height}")
                st.write("**Colour mode:** RGB")
                st.write("**Input size:** 384 × 384")

                st.info(
                    "The image is fundus-cropped, padded to 384 × 384, "
                    "enhanced with Ben Graham local contrast normalization, "
                    "and evaluated using 4× Test-Time Augmentation."
                )

            if st.button(
                "Analyze Retinal Image",
                type="primary",
                use_container_width=True
            ):

                with st.spinner("Loading model and analyzing image..."):
                    model = load_prediction_model()

                    predicted_class, probabilities = predict_improved_image(
                        image_bytes,
                        model,
                        class_multipliers=CLASS_MULTIPLIERS
                    )

                reference_grade, reference_name = get_reference_label(
                    uploaded_file.name
                )

                st.session_state["prediction"] = {
                    "filename": uploaded_file.name,
                    "predicted_class": predicted_class,
                    "probabilities": probabilities,
                    "reference_grade": reference_grade
                }

            result = st.session_state.get("prediction")

            if result and result["filename"] == uploaded_file.name:

                predicted_class = result["predicted_class"]
                probabilities = result["probabilities"]
                reference_grade = result["reference_grade"]

                st.divider()
                st.subheader("Prediction Results")

            

                r1, r2, r3 = st.columns(3)

                r1.metric(
                    "Predicted Grade",
                    f"Grade {predicted_class}"
                )

                r2.metric(
                    "Severity",
                    CLASS_NAMES[predicted_class]
                )

                r3.metric(
                    "Model Confidence",
                    f"{probabilities[predicted_class] * 100:.2f}%"
                )

            

                st.markdown("### Severity Description")
                st.write(SEVERITY[predicted_class]["description"])
                st.write(SEVERITY[predicted_class]["action"])

                st.markdown("### Class Probability Distribution")

                probability_df = pd.DataFrame({
                    "Severity": [
                        f"Grade {i} - {CLASS_NAMES[i]}"
                        for i in range(5)
                    ],
                    "Probability (%)": [
                        float(p) * 100 for p in probabilities
                    ]
                })

                st.bar_chart(
                    probability_df.set_index("Severity"),
                    horizontal=True
                )

                st.markdown("### Dataset Reference Verification")

                if reference_grade is not None:
                    if predicted_class == reference_grade:
                        st.success(
                            f"Prediction matches the APTOS reference: "
                            f"Grade {reference_grade} — "
                            f"{CLASS_NAMES[reference_grade]}"
                        )
                    else:
                        st.warning(
                            f"Prediction differs from the APTOS reference. "
                            f"Model: Grade {predicted_class} "
                            f"({CLASS_NAMES[predicted_class]}). "
                            f"Reference: Grade {reference_grade} "
                            f"({CLASS_NAMES[reference_grade]})."
                        )
                else:
                    st.info(
                        "No matching ground-truth label was found. "
                        "This image may not be from the APTOS training set."
                    )

                report = create_prediction_report(
                    uploaded_file.name,
                    predicted_class,
                    probabilities,
                    reference_grade
                )

                st.download_button(
                    "⬇️ Download Prediction Report",
                    data=report,
                    file_name=f"RetinaAI_Report_{Path(uploaded_file.name).stem}.txt",
                    mime="text/plain",
                    use_container_width=True
                )

                st.warning(
                    "Research prototype only. Model confidence is not "
                    "clinical certainty. This prediction must not be "
                    "used as a medical diagnosis."
                )

        except Exception as error:
            st.error(f"Unable to process image: {error}")

    else:
        st.info("Upload a retinal fundus image to begin.")


# =========================================================
# MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    st.title("📊 Model Performance")
    st.write(
        "Evaluation results from the improved fine-tuned ResNet50 model "
        "(4× TTA + validation-calibrated probabilities) on the held-out APTOS test split."
    )

    cols = st.columns(5)

    for col, (name, value) in zip(cols[:4], METRICS.items()):
        col.metric(name, f"{value:.2f}%")
    cols[4].metric("Quadratic Weighted Kappa", f"{QWK_SCORE:.4f}")

    st.markdown("### Confusion Matrix")

    if CONFUSION_MATRIX_PATH.exists():
        st.image(
            str(CONFUSION_MATRIX_PATH),
            caption="Improved ResNet50 (4× TTA + Calibrated) confusion matrix",
            use_container_width=True
        )
    else:
        st.info("Confusion matrix image not found.")

    st.markdown("### Per-Class Test Results")

    st.dataframe(
        PER_CLASS_RESULTS.style.format({
            "Precision": "{:.2f}",
            "Recall": "{:.2f}",
            "F1-score": "{:.2f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Metrics are loaded from reports/improved_resnet50_results.json "
        "(550-image held-out APTOS test split)."
    )


# =========================================================
# DATASET
# =========================================================

elif page == "Dataset":

    st.title("🗂️ Dataset Information")

    st.write(
        "RetinaAI uses the APTOS 2019 Blindness Detection dataset."
    )

    st.markdown("### Dataset Overview")

    st.metric("Total labelled images", "3,662")

    distribution = pd.DataFrame({
        "Severity": CLASS_NAMES,
        "Images": [1805, 370, 999, 193, 295]
    })

    st.bar_chart(
        distribution.set_index("Severity"),
        horizontal=True
    )

    st.markdown("### Dataset Split")

    split = pd.DataFrame({
        "Subset": ["Training", "Validation", "Testing"],
        "Images": [2563, 549, 550]
    })

    st.dataframe(split, use_container_width=True, hide_index=True)

    st.markdown("### Ground Truth Labels")

    st.write(
        "APTOS stores image identifiers and diagnosis grades in "
        "a CSV file named train.csv. The application can use this "
        "file to verify predictions for matching training images."
    )

    if CSV_PATH.exists():
        st.success("APTOS train.csv found.")
    else:
        st.warning("APTOS train.csv was not found at the expected location.")


# =========================================================
# MODEL INFORMATION
# =========================================================

elif page == "Model Information":

    st.title("🧠 Model Architecture")

    st.markdown("### ResNet50 Transfer Learning")

    st.write(
        "ResNet50 is a 50-layer residual convolutional neural network. "
        "The project uses ImageNet pretrained weights as the starting point."
    )

    st.markdown("""
    **Architecture pipeline**

    1. Retinal fundus image input
    2. Tight fundus border crop, 384 × 384 square pad, and Ben Graham contrast enhancement
    3. ResNet50 feature extraction (conv4 + conv5 fine-tuned, BatchNorm frozen)
    4. Global Average Pooling
    5. Dropout regularization (0.4)
    6. Dense layer with five output classes (softmax)
    7. 4× flip Test-Time Augmentation + validation-tuned calibration
    """)

    st.markdown("### Training Configuration")

    config = pd.DataFrame({
        "Parameter": [
            "Architecture",
            "Pretrained weights",
            "Input resolution",
            "Output classes",
            "Batch size",
            "Stage 1 / Stage 2 epochs",
            "Fine-tuning blocks",
            "Loss & regularization",
            "Optimizer",
            "Inference enhancement"
        ],
        "Value": [
            "ResNet50 (Improved)",
            "ImageNet",
            "384 × 384 × 3",
            "5",
            "16",
            "10 warmup / up to 30 fine-tuning (early stopping)",
            "conv4 + conv5 (BatchNorm frozen)",
            "Label-smoothed CCE (0.05) + softened class weights",
            "AdamW (1e-3 → 1e-4, ReduceLROnPlateau)",
            "4× flip TTA + validation class calibration"
        ]
    })

    st.dataframe(config, use_container_width=True, hide_index=True)

    st.markdown("### Preprocessing")

    st.write(
        "Images are decoded in memory using OpenCV, converted from BGR to RGB, "
        "cropped tightly around the circular fundus disc, padded to a 384 × 384 "
        "square canvas, enhanced with foreground-masked Ben Graham local contrast "
        "normalization, and normalized using ResNet50 preprocessing."
    )

    st.markdown("### Model File")

    if MODEL_PATH.exists():
        st.success("Fine-tuned model file found.")
        st.write(f"Model: `{MODEL_PATH.name}`")
        st.write(
            f"File size: {MODEL_PATH.stat().st_size / (1024 * 1024):.1f} MB"
        )
    else:
        st.error("Fine-tuned model file not found.")


# =========================================================
# ABOUT
# =========================================================

elif page == "About":

    st.title("About RetinaAI")

    st.markdown("""
    RetinaAI is an academic deep learning project designed to
    classify diabetic retinopathy severity from retinal fundus images.

    **Project objectives**
    - Apply transfer learning to retinal image classification.
    - Develop a five-class severity prediction system.
    - Evaluate model performance using classification metrics.
    - Build an interactive interface for image analysis.

    **Technologies**
    - Python
    - TensorFlow / Keras
    - ResNet50
    - OpenCV
    - Streamlit
    - Scikit-learn
    - APTOS 2019 dataset
    """)

    st.markdown("### Important Limitations")

    st.warning("""
    RetinaAI is an experimental academic prototype. It has not been
    clinically validated, and its performance is not sufficient to
    establish a medical diagnosis. It must not replace examination
    by an ophthalmologist or other qualified healthcare professional.
    """)

    st.caption("RetinaAI | Academic Research Project")


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    RetinaAI · Diabetic Retinopathy Severity Prediction
    <br>
    Academic Research Prototype · Not for Clinical Diagnosis
</div>
""", unsafe_allow_html=True)
