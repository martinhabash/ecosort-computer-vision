"""EcoSort upload page.

Run:  streamlit run app.py
"""

import sys
import time
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.append(str(Path(__file__).parent / "src"))
from config import CLASSES, LOW_CONFIDENCE, MODEL_DIR, SORTING_TIPS  # noqa: E402
from predict import predict_image  # noqa: E402

st.set_page_config(page_title="EcoSort", layout="centered")


@st.cache_resource
def load_model():
    from tensorflow import keras
    return keras.models.load_model(MODEL_DIR / "ecosort_mobilenetv2.keras")


st.title("EcoSort")
st.write("Upload a photo of **one** waste item. EcoSort guesses the material "
         "and gives a sorting tip. Rules are different in every city, so treat "
         "this as a first guess, not the final answer.")

uploaded = st.file_uploader("Photo", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded)
    model = load_model()

    t0 = time.perf_counter()
    label, conf, probs = predict_image(model, image)
    seconds = time.perf_counter() - t0

    left, right = st.columns([1, 1])
    left.image(image, use_container_width=True)

    with right:
        if conf < LOW_CONFIDENCE:
            st.warning(f"Not sure. Best guess: **{label}** ({conf:.0%})")
        else:
            st.success(f"**{label.capitalize()}** ({conf:.0%})")
        st.write(SORTING_TIPS[label])
        st.caption(f"Answer in {seconds:.2f} s")

        st.write("All classes:")
        for c, p in sorted(zip(CLASSES, probs), key=lambda x: -x[1]):
            st.progress(float(p), text=f"{c} {p:.0%}")
