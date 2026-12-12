import cv2
import numpy as np


IMAGE_SIZE = 64


def preprocess_image(image_path):
    # Convert TensorFlow byte paths into normal strings
    if isinstance(image_path, np.ndarray):
        image_path = image_path.item()

    if isinstance(image_path, bytes):
        image_path = image_path.decode("utf-8")

    # Read image using OpenCV
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize to 64x64
    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    # Normalize pixel values to 0-1
    image = image.astype(np.float32) / 255.0

    return image