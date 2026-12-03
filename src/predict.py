"""Predict the waste type of one photo.

Run:  python src/predict.py path/to/photo.jpg
"""

import sys

import numpy as np
from PIL import Image, ImageOps

from config import CLASSES, IMG_SIZE, LOW_CONFIDENCE, MODEL_DIR, SORTING_TIPS


def prepare(image):
    """PIL image (any size) -> array the model expects."""
    image = ImageOps.exif_transpose(image)  # phone photos can be stored sideways
    image = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return np.asarray(image, dtype="float32")[None]  # shape (1, 224, 224, 3)


def predict_image(model, image):
    """Accepts a file path or a PIL image. Returns (label, confidence, all_probs)."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    probs = model.predict(prepare(image), verbose=0)[0]
    i = int(probs.argmax())
    return CLASSES[i], float(probs[i]), probs


if __name__ == "__main__":
    from tensorflow import keras

    model = keras.models.load_model(MODEL_DIR / "ecosort_mobilenetv2.keras")
    for path in sys.argv[1:]:
        label, conf, probs = predict_image(model, path)
        note = "  (low confidence, double-check)" if conf < LOW_CONFIDENCE else ""
        print(f"{path}: {label} {conf:.0%}{note}")
        print("   tip:", SORTING_TIPS[label])
