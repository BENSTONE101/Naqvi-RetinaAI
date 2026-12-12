"""
Retinal fundus preprocessing for the improved ResNet50 pipeline.

Applies tight black-margin cropping, aspect-ratio-preserving square padding,
and foreground-masked Ben Graham local contrast enhancement.
"""

import cv2
import numpy as np
from tensorflow.keras.applications.resnet50 import preprocess_input


IMAGE_SIZE = 384


def crop_fundus_margins(image_rgb, tol=7):
    """Crop uninformative dark borders around the circular fundus region."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > tol

    if not np.any(mask):
        return image_rgb

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]

    cropped = image_rgb[y_min:y_max + 1, x_min:x_max + 1]
    if cropped.shape[0] < 16 or cropped.shape[1] < 16:
        return image_rgb
    return cropped


def resize_and_pad_square(image_rgb, image_size=IMAGE_SIZE):
    """Resize preserving aspect ratio and center on a black square canvas."""
    height, width = image_rgb.shape[:2]
    scale = min(image_size / width, image_size / height)

    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(
        image_rgb,
        (new_width, new_height),
        interpolation=interpolation,
    )

    canvas = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    x_offset = (image_size - new_width) // 2
    y_offset = (image_size - new_height) // 2
    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width,
    ] = resized
    return canvas


def apply_ben_graham_enhancement(canvas_rgb, sigma=10, tol=7):
    """Apply foreground-masked Ben Graham local contrast normalization."""
    gray = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2GRAY)
    foreground = (gray > tol).astype(np.uint8)

    # Slightly erode foreground mask to avoid edge halo artifacts at the disc rim.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    clean_mask = cv2.erode(foreground, kernel, iterations=1)
    if not np.any(clean_mask):
        clean_mask = foreground

    blurred = cv2.GaussianBlur(canvas_rgb, (0, 0), sigmaX=sigma)
    enhanced = cv2.addWeighted(canvas_rgb, 4.0, blurred, -4.0, 128.0)
    enhanced = np.where(clean_mask[:, :, None] > 0, enhanced, 0)
    return enhanced.astype(np.uint8)


def preprocess_fundus_rgb_uint8(image_rgb, image_size=IMAGE_SIZE):
    """Produce a 384x384 uint8 enhanced fundus image (before ResNet50 scaling)."""
    cropped = crop_fundus_margins(image_rgb)
    canvas = resize_and_pad_square(cropped, image_size=image_size)
    return apply_ben_graham_enhancement(canvas)


def load_fundus_uint8(image_path, image_size=IMAGE_SIZE):
    """Load an image from disk and return an enhanced uint8 RGB array."""
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Unable to load image: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return preprocess_fundus_rgb_uint8(image_rgb, image_size=image_size)


def load_and_preprocess_fundus(image_path, image_size=IMAGE_SIZE):
    """Load an image from disk and return ResNet50-ready float32 input."""
    enhanced = load_fundus_uint8(image_path, image_size=image_size)
    return preprocess_input(enhanced.astype(np.float32))


def preprocess_fundus_bytes(image_bytes, image_size=IMAGE_SIZE):
    """Decode uploaded image bytes in memory and return ResNet50-ready float32 input."""
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Unable to decode image bytes.")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    enhanced = preprocess_fundus_rgb_uint8(image_rgb, image_size=image_size)
    return preprocess_input(enhanced.astype(np.float32))
