import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

st.set_page_config(page_title="SmartSign Global", page_icon="🚦")
st.title("SmartSign Global")
st.caption("Identify a common traffic sign from a cropped photo.")

root = Path(__file__).resolve().parent
if not (root / "best_model.keras").exists() or not (root / "class_names.json").exists():
    st.info("Train the global notebook first, then place best_model.keras and class_names.json beside app.py.")
    st.stop()

@st.cache_resource
def load_model():
    return keras.models.load_model(root / "best_model.keras", compile=False)

model = load_model()
with open(root / "class_names.json") as f:
    names = json.load(f)
if model.output_shape[-1] != len(names):
    st.error("Model and class names do not match. Export both from the same notebook run.")
    st.stop()

upload = st.file_uploader("Upload a road sign image", type=["jpg", "jpeg", "png", "webp"])
if upload:
    image = Image.open(upload).convert("RGB")
    width, height = image.size
    st.image(image, caption="Uploaded image", width=300)
    if st.checkbox("Crop to the sign", value=True):
        left, right = st.slider("Horizontal crop (%)", 0, 100, (0, 100))
        top, bottom = st.slider("Vertical crop (%)", 0, 100, (0, 100))
        box = (int(width * left/100), int(height * top/100),
               int(width * right/100), int(height * bottom/100))
        if box[2] <= box[0] or box[3] <= box[1]:
            st.warning("Choose a non-empty crop.")
            st.stop()
        image = image.crop(box)
    st.image(image, caption="Sign given to the model", width=240)

    _, h, w, _ = model.input_shape
    pixels = np.array(image.resize((w, h)), dtype=np.uint8)[None, ...]
    scores = model.predict(pixels, verbose=0)[0]
    top3 = np.argsort(scores)[-3:][::-1]
    st.subheader(names[str(top3[0])])
    st.metric("Model score (not calibrated)", f"{scores[top3[0]]:.1%}")
    if scores[top3[0]] < 0.65:
        st.warning("Low score: try a clearer, closer crop.")
    st.subheader("Top three predictions")
    for i in top3:
        st.write(f"{names[str(i)]} — {scores[i]:.1%}")
        st.progress(float(scores[i]))
    st.caption("Only recognizes trained sign types. Unseen signs can receive incorrect high scores. Not for driving decisions.")
