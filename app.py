
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Aerial Object Classifier",
    page_icon="🦅"
)

MODEL_PATH = "Best_Aerial_Object_Model.tflite"

@st.cache_resource
def load_model():
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    return interpreter

st.title("🦅 Aerial Object Classification")
st.subheader("Bird vs Drone")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Classify Image"):
        with st.spinner("Analyzing image..."):
            interpreter = load_model()

            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()

            image = image.resize((224, 224))
            img_array = np.array(image).astype(np.float32) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            interpreter.set_tensor(
                input_details[0]["index"], img_array
            )
            interpreter.invoke()

            prediction = interpreter.get_tensor(
                output_details[0]["index"]
            )

            confidence = float(np.array(prediction).ravel()[0])

            if confidence >= 0.5:
                result = "DRONE 🚁"
                score = confidence
            else:
                result = "BIRD 🐦"
                score = 1 - confidence

        st.success(f"Prediction: {result}")
        st.metric("Confidence", f"{score * 100:.2f}%")
        st.progress(float(np.clip(score, 0, 1)))

st.divider()
st.caption("Aerial Object Classification Project | ResNet50")

