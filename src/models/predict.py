"""
Inference utilities for diabetic retinopathy severity prediction.
"""

import os
import tempfile

import cv2
import numpy as np
from tensorflow.keras.applications.resnet50 import preprocess_input

from src.data.fundus_preprocessing import IMAGE_SIZE, preprocess_fundus_rgb_uint8
from src.data.preprocessing import load_and_preprocess_image


CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]


def predict_improved_image(image_bytes, model, class_multipliers=None):
    """
    Predict DR severity using fundus cropping, Ben Graham enhancement,
    4x flip Test-Time Augmentation, and optional validation-tuned scaling.
    """
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Unable to decode uploaded image.")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    enhanced = preprocess_fundus_rgb_uint8(image_rgb, image_size=IMAGE_SIZE)

    views = np.stack(
        [
            enhanced,
            enhanced[:, ::-1, :],
            enhanced[::-1, :, :],
            enhanced[::-1, ::-1, :],
        ],
        axis=0,
    ).astype(np.float32)

    batch = preprocess_input(views)
    probabilities = np.mean(model.predict(batch, verbose=0), axis=0).astype(np.float64)

    if class_multipliers is not None:
        multipliers = np.asarray(class_multipliers, dtype=np.float64)
        scaled = probabilities * multipliers
        total = scaled.sum()
        if total > 0:
            probabilities = scaled / total

    predicted_class = int(np.argmax(probabilities))
    return predicted_class, probabilities


def predict_image(image_bytes, model):
    """
    Predict diabetic retinopathy severity from uploaded image bytes.

    Args:
        image_bytes: Uploaded retinal image in bytes.
        model: Loaded TensorFlow/Keras classification model.

    Returns:
        predicted_class: Integer class index (0-4).
        probabilities: Prediction probabilities for all five classes.
    """

    # Temporarily save the uploaded image.
    with tempfile.NamedTemporaryFile(
        suffix=".png",
        delete=False
    ) as temporary_file:
        temporary_file.write(image_bytes)
        temporary_path = temporary_file.name

    try:
        # Apply the same preprocessing used during training.
        processed_image = load_and_preprocess_image(temporary_path)

        # Add batch dimension.
        input_image = np.expand_dims(processed_image, axis=0)

        # Generate predictions.
        probabilities = model.predict(input_image, verbose=0)[0]

        predicted_class = int(np.argmax(probabilities))

        return predicted_class, probabilities

    finally:
        # Remove temporary image.
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
