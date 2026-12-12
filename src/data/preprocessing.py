"""
Image preprocessing utilities for the Diabetic Retinopathy Predictor.

Uses aspect-ratio-preserving resizing and ResNet50 preprocessing.
"""

import cv2
import numpy as np
from tensorflow.keras.applications.resnet50 import preprocess_input


IMAGE_SIZE = 384


def load_and_preprocess_image(image_path, image_size=IMAGE_SIZE):
    """
    Load and preprocess a retinal fundus image.

    Args:
        image_path (str): Path to the retinal image.
        image_size (int): Target image width and height.

    Returns:
        np.ndarray: Preprocessed RGB image for ResNet50.
    """

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Unable to load image: {image_path}")

    # Convert BGR to RGB.
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    height, width = image.shape[:2]

    # Calculate scale while preserving aspect ratio.
    scale = min(image_size / width, image_size / height)

    new_width = int(round(width * scale))
    new_height = int(round(height * scale))

    # Resize using appropriate interpolation.
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=interpolation
    )

    # Create a black square canvas.
    canvas = np.zeros((image_size, image_size, 3), dtype=np.uint8)

    # Center the resized retinal image.
    x_offset = (image_size - new_width) // 2
    y_offset = (image_size - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    # Apply ResNet50 preprocessing.
    processed_image = preprocess_input(canvas.astype(np.float32))

    return processed_image
