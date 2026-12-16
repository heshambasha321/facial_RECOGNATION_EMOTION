import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from emotion_predictor import load_model, analyze_image

st.title("Facial Expression Recognition")


@st.cache_resource
def get_model():
    return load_model("emotion_model")


clf = get_model()


def show(file):
    img = np.array(ImageOps.exif_transpose(Image.open(file)).convert("RGB"))
    annotated, results = analyze_image(clf, img)
    st.image(annotated)
    if len(results) == 0:
        st.warning("No face detected")
    for r in results:
        st.success(f"Emotion: {r['emotion']} ({r['confidence'] * 100:.1f}%)")
        st.bar_chart(pd.DataFrame({"probability": r["scores"]}))


tab1, tab2 = st.tabs(["Upload image", "Webcam"])

with tab1:
    up = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    if up is not None:
        show(up)

with tab2:
    cam = st.camera_input("Take a picture")
    if cam is not None:
        show(cam)