from PIL import Image, ExifTags
import cv2
import numpy as np


def load_image(path):
    image = Image.open(path)

    try:
        for orientation in ExifTags.TAGS.keys():
            if ExifTags.TAGS[orientation] == 'Orientation':
                break

        exif = image._getexif()
        if exif is not None:
            orientation_value = exif.get(orientation)

            if orientation_value == 3:
                image = image.rotate(180, expand=True)
            elif orientation_value == 6:
                image = image.rotate(270, expand=True)
            elif orientation_value == 8:
                image = image.rotate(90, expand=True)

    except Exception:
        pass

    # Convert PIL → OpenCV
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


# ── CLAHE-based contrast enhancement for OCR ─────────────────────────────────
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
    """Apply fast contrast enhancement to improve OCR accuracy and speed.

    Converts to grayscale, applies CLAHE (Contrast Limited Adaptive
    Histogram Equalization), then converts back to BGR so PaddleOCR
    receives its expected 3-channel input.

    Benefits:
    - Enhances text contrast vs background → fewer ambiguous regions
    - Reduces noise PaddleOCR must filter internally → faster inference
    - Improves accuracy on low-contrast / poorly lit documents
    - Single-channel processing is faster than 3-channel
    """
    if image is None:
        return image

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply CLAHE for local contrast enhancement
    enhanced = _clahe.apply(gray)

    # Convert back to BGR (3-channel) for PaddleOCR compatibility
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
