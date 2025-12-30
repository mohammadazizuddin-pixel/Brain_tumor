import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os

st.title("🧠 Brain Tumor Detection System")

# Step 1: Check if the model file exists
model_path = 'brain_tumor_model.h5'

if not os.path.exists(model_path):
    st.error(f"❌ Error: Model file '{model_path}' not found in this folder!")
    st.info("Make sure your .h5 file is in the same folder as this app.py script.")
else:
    # Step 2: Load the model with a spinner
    @st.cache_resource
    def load_my_model():
        return tf.keras.models.load_model(model_path)

    try:
        model = load_my_model()
        st.success("✅ Model loaded successfully!")
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")

    # Step 3: File Uploader
    uploaded_file = st.file_uploader("Upload an MRI Image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption='Uploaded MRI.', use_container_width=True)
        
        if st.button('Detect Tumor'):
            with st.spinner('Analyzing...'):
                # Preprocessing
                img = image.resize((224, 224))
                img_array = np.array(img.convert('RGB')) / 255.0
                img_array = np.expand_dims(img_array, axis=0)

                # Prediction
                predictions = model.predict(img_array)
                score = predictions[0][0] # Assuming sigmoid output

                if score > 0.5:
                    st.subheader(f"Prediction: **Tumor Detected**")
                    st.write(f"Confidence: {score*100:.2f}%")
                else:
                    st.subheader(f"Prediction: **No Tumor**")
                    st.write(f"Confidence: {(1-score)*100:.2f}%")