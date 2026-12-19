import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

st.set_page_config(page_title="Fruit & Vegetable Classifier", page_icon="🍎", layout="centered")

MODEL_PATH = Path("model.keras")  # Change this if your trained model has a different filename.
LABELS_PATH = Path("labels.txt")
IMAGE_SIZE = (224, 224)  # Change to the image size used when training your model.

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(MODEL_PATH)

def load_labels():
    if LABELS_PATH.exists():
        return [line.strip() for line in LABELS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    return None

st.title("🍎 Fruit and Vegetable Classification")
st.write("Upload an image and let the trained machine-learning model classify it.")

model = load_model()
labels = load_labels()

if model is None:
    st.warning(
        "Your trained model file is missing. Put your model.keras file in this "
        "folder (or update MODEL_PATH in app.py), then restart the app."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "Choose a fruit or vegetable image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    if st.button("Classify image", type="primary"):
        with st.spinner("Classifying..."):
            resized = image.resize(IMAGE_SIZE)
            image_array = np.asarray(resized, dtype=np.float32)

            # Most image classifiers trained with rescaling expect values in [0, 1].
            # If your training pipeline used a different preprocessing method,
            # apply that same preprocessing here.
            image_array = image_array / 255.0
            batch = np.expand_dims(image_array, axis=0)

            predictions = np.asarray(model.predict(batch, verbose=0))
            scores = predictions[0]

            # This starter app assumes a single-label classifier whose final layer
            # returns one score per class (usually softmax probabilities).
            if scores.ndim != 1 or scores.size == 0:
                st.error("The model output format is not supported by this starter app.")
                st.stop()

            class_index = int(np.argmax(scores))
            confidence = float(scores[class_index])

            if labels and class_index < len(labels):
                predicted_label = labels[class_index]
            else:
                predicted_label = f"Class {class_index}"

        st.success(f"Prediction: **{predicted_label}**")
        st.metric("Model score", f"{confidence * 100:.2f}%")
        st.caption(
            "The displayed score is the model's output for the predicted class. "
            "It is not necessarily a calibrated probability."
        )
else:
    st.info("Upload an image to begin.")

st.divider()
st.caption("Fruit and Vegetable Classification Model — Streamlit deployment")
