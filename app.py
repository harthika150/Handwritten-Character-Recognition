import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✍️"
)

st.title("Handwritten Digit Recognition")

st.write("Upload a handwritten digit image")

model = tf.keras.models.load_model(
    "handwritten_digit_model.keras"
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    st.image(image, caption="Uploaded Image")

    image = image.resize((28, 28))

    image = np.array(image)

    image = 255 - image

    image = image / 255.0

    image = image.reshape(1, 28, 28, 1)

    prediction = model.predict(image)

    digit = np.argmax(prediction)

    confidence = np.max(prediction) * 100

    st.success(f"Predicted Digit: {digit}")

    st.write(f"Confidence: {confidence:.2f}%")