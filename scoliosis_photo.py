"""Fitur HOG dan inferensi foto untuk demo klasifikasi akademik."""

from io import BytesIO

import joblib
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog


FEATURE_VERSION = "back-photo-hog-v1"
LABELS = {0: "Normal (label dataset)", 1: "Scoliosis (label dataset)"}


def open_photo(payload):
    with Image.open(BytesIO(payload)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def photo_features(payload):
    image = ImageOps.fit(open_photo(payload), (96, 128), Image.Resampling.LANCZOS)
    grayscale = np.asarray(image.convert("L"), dtype=np.float32) / 255
    return hog(
        grayscale,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )


def predict_photo(payload, bundle_path="svm_foto_punggung.joblib"):
    """Muat artefak buatan sendiri dan klasifikasikan satu foto dalam memori."""
    bundle = joblib.load(bundle_path)
    if bundle["feature_version"] != FEATURE_VERSION:
        raise ValueError("Versi fitur foto dan model berbeda.")
    feature_vector = photo_features(payload)
    predicted = int(bundle["model"].predict(feature_vector.reshape(1, -1))[0])
    return LABELS[predicted]
