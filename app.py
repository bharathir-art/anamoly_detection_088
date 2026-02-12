import streamlit as st
import tensorflow as tf
import numpy as np
import joblib
import os

# This identifies the directory where app.py actually lives
current_dir = os.path.dirname(os.path.abspath(__file__))

# Define paths relative to the script location
MODEL_PATH = os.path.join(current_dir, 'anomaly_detection_model.h5')
SCALER_PATH = os.path.join(current_dir, 'scaler.pkl')
PCA_PATH = os.path.join(current_dir, 'pca_transformer.pkl')

# Load the brain of the project
model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
pca = joblib.load(PCA_PATH)
st.set_page_config(page_title="ICU Anomaly Monitor", page_icon="🏥")
st.title("🏥 ICU Patient Anomaly Detection")
st.markdown("Enter the patient's current vital signs to calculate anomaly risk.")

# Create input fields for the 5 selected vitals
col1, col2 = st.columns(2)
with col1:
    v1 = st.number_input("Creatinine (mg/dL)", value=1.0)
    v2 = st.number_input("Glucose (mg/dL)", value=100.0)
    v3 = st.number_input("Hemoglobin (g/dL)", value=12.0)
with col2:
    v4 = st.number_input("Lactate (mmol/L)", value=1.5)
    v5 = st.number_input("pH", value=7.4)

if st.button("Predict Anomaly Risk"):
    # Preprocessing Pipeline (Normalization -> PCA)
    raw_data = np.array([[v1, v2, v3, v4, v5]])
    standardized = scaler.transform(raw_data)
    reduced = pca.transform(standardized)
    
    # Reshape for CNN-LSTM (Sequence length 24)
    # For a single point inference, we tile the data to simulate a steady state sequence
    input_seq = np.tile(reduced, (1, 24, 1)).reshape(1, 24, -1, 1)
    
    # Inference
    prediction = model.predict(input_seq)[0][0]
    
    # Display Result
    st.subheader("Results:")
    if prediction > 0.5:
        st.error(f"⚠️ ANOMALY DETECTED (Risk: {prediction:.2%})")
        st.write("Immediate clinical review recommended.")
    else:
        st.success(f"✅ PATIENT STABLE (Risk: {prediction:.2%})")