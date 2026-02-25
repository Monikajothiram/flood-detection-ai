import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import os
import matplotlib.pyplot as plt

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="Flood Detection AI", page_icon="🌊", layout="centered")

st.markdown("<h1 style='text-align: center;'>🌊 Flood Detection from Satellite Image</h1>", unsafe_allow_html=True)
st.markdown("---")

# ------------------ LOAD MODEL ------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "flood_detection_model.keras")

try:
    model = tf.keras.models.load_model(model_path, compile=False)
    st.success("✅ Model Loaded Successfully!")
except Exception as e:
    st.error(f"❌ Model loading failed: {e}")
    st.stop()

# ------------------ FILE UPLOAD ------------------
uploaded_file = st.file_uploader("📤 Upload Satellite Image", type=["jpg", "png", "jpeg"])


if uploaded_file is not None:

    col1, col2 = st.columns(2)

    with col1:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", width="stretch")

    # Preprocess
    img = np.array(image)
    img = cv2.resize(img, (128, 128))
    img = img / 255.0
    img = np.reshape(img, (1, 128, 128, 3))

    # Prediction
    prediction = model.predict(img)
    confidence = float(prediction[0][0])

    flooded_prob = 1 - confidence
    non_flooded_prob = confidence

    with col2:
        st.subheader("📊 Prediction Result")

        if confidence > 0.5:
            st.success("✅ Non-Flooded Area Detected")
            st.progress(int(non_flooded_prob * 100))
        else:
            st.error("🚨 Flooded Area Detected")
            st.progress(int(flooded_prob * 100))

        st.write(f"**Non-Flooded Probability:** {non_flooded_prob*100:.2f}%")
        st.write(f"**Flooded Probability:** {flooded_prob*100:.2f}%")

        # ----------- BAR CHART -----------
        fig, ax = plt.subplots()
        labels = ["Non-Flooded", "Flooded"]
        values = [non_flooded_prob, flooded_prob]
        ax.bar(labels, values)
        ax.set_ylim([0, 1])
        ax.set_ylabel("Probability")
        ax.set_title("Prediction Confidence")

        st.pyplot(fig)

st.markdown("---")
st.caption("Developed using TensorFlow & Streamlit 🚀")