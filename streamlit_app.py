"""
Minimal Streamlit app wrapping the same pretrained YOLO car-damage model
used in the Render test, for a side-by-side hosting comparison.
"""

import time

import streamlit as st
from PIL import Image
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Car Damage Detection", layout="centered")


@st.cache_resource
def load_model():
    """
    Cached so the model loads once per app process, not on every rerun.
    Without this, Streamlit's rerun-on-interaction model would reload
    YOLO on every single user click — instant free-tier death.
    """
    model_path = hf_hub_download(
        repo_id="vineetsarpal/yolov11n-car-damage",
        filename="best.pt",
    )
    return YOLO(model_path)


st.title("Car Damage Detection — Streamlit Cloud Test")
st.caption("Testing hosting limits with a pretrained YOLOv11n model")

model = load_model()

uploaded_file = st.file_uploader("Upload a car photo", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    # Same 640px cap as the Render version, for a fair comparison.
    image.thumbnail((640, 640))

    st.image(image, caption="Input", use_column_width=True)

    start = time.time()
    results = model.predict(image, verbose=False)
    elapsed = round(time.time() - start, 3)
    r = results[0]

    st.image(r.plot(), caption="Detections", use_column_width=True)

    detections = []
    for box in r.boxes:
        detections.append({
            "label": r.names[int(box.cls[0])],
            "confidence": round(float(box.conf[0]), 4),
        })

    st.write(f"**Inference time:** {elapsed}s")
    st.write(f"**Detections:** {len(detections)}")
    st.json(detections)
