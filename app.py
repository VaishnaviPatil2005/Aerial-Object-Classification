
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

st.set_page_config(
    page_title="Aerial Object Classifier",
    page_icon="🦅",
    layout="centered"
)

MODEL_PATH = "/content/Best_Aerial_Object_Model.keras"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

st.title("🦅 Aerial Object Classification")
st.subheader("Bird vs Drone Detection")

st.write(
    "Upload an aerial image to identify whether it contains a Bird or Drone."
)

uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Classify Image"):

        with st.spinner("Analyzing image..."):

            model = load_model()

            image = image.resize((224, 224))

            image_array = np.array(image).astype("float32") / 255.0

            image_array = np.expand_dims(image_array, axis=0)

            prediction = model.predict(image_array, verbose=0)

            confidence = float(prediction[0][0])

            if confidence >= 0.5:
                result = "DRONE 🚁"
                score = confidence
            else:
                result = "BIRD 🐦"
                score = 1 - confidence

        st.success(f"Prediction: {result}")

        st.metric(
            "Confidence",
            f"{score * 100:.2f}%"
        )

        st.progress(float(score))

st.divider()

st.write("Aerial Object Classification Project")
st.write("Powered by Deep Learning - ResNet50")
