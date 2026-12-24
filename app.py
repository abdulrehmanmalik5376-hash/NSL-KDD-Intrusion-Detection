import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="AI Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ AI Network Intrusion Detection System")
st.write("Upload NSL-KDD network records to detect suspicious connections.")

MODEL_PATH = "NSL_KDD_SMOTE_Model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    st.error("Trained model file not found.")
    st.stop()

model = load_model()

st.success("AI Model Loaded Successfully!")

st.subheader("Upload Network Data")
uploaded_file = st.file_uploader(
    "Upload a CSV file containing NSL-KDD features",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)

        if "label" in data.columns:
            data = data.drop(columns=["label"])

        if "difficulty" in data.columns:
            data = data.drop(columns=["difficulty"])

        if "category" in data.columns:
            data = data.drop(columns=["category"])

        if "binary" in data.columns:
            data = data.drop(columns=["binary"])

        predictions = model.predict(data)

        results = data.copy()
        results["Prediction"] = predictions
        results["Status"] = results["Prediction"].apply(
            lambda x: "NORMAL" if x == "normal" else "ATTACK DETECTED"
        )

        st.subheader("Detection Results")

        total = len(results)
        attacks = (results["Status"] == "ATTACK DETECTED").sum()
        normal = total - attacks

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Connections", total)
        col2.metric("Normal Connections", normal)
        col3.metric("Attacks Detected", attacks)

        st.dataframe(results, use_container_width=True)

        csv = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Prediction Results",
            csv,
            "NSL_KDD_Predictions.csv",
            "text/csv"
        )

    except Exception as e:
        st.error(f"Could not process this CSV: {e}")
        st.info(
            "Please upload a CSV with the original 41 NSL-KDD feature columns."
        )
