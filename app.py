
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf


# ==========================================
# 1. Project paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
PREPROCESSING_FILE = BASE_DIR / "preprocessing.joblib"
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🎀",
    layout="centered"
)


# ==========================================
# 2. Pastel styling
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');

.stApp {
    background: #fff9fc;
    font-family: 'Nunito', sans-serif;
}

.block-container {
    max-width: 900px;
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #8e6481 !important;
}

p, label {
    color: #665766;
}

div[data-baseweb="select"] > div,
.stNumberInput input {
    background: #fff !important;
    border: 1px solid #ead8e5 !important;
    border-radius: 10px !important;
}

.stButton > button,
.stFormSubmitButton > button {
    background: #e8c9dc;
    color: #674e63;
    border: 0;
    border-radius: 10px;
    font-weight: 800;
    min-height: 2.8rem;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #ddbad1;
    color: #674e63;
    border: 0;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #fff;
    border: 1px solid #f0e2ec;
    border-radius: 15px;
}

.result {
    background: #edf6f0;
    border: 1px solid #d9eadf;
    border-radius: 14px;
    padding: 18px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. Model files
# ==========================================

MODEL_FILES = {
    "ANN-SLP": MODEL_DIR / "ann_slp.keras",
    "ANN-MLP": MODEL_DIR / "ann_mlp.keras",
    "ANN-SLP + PCA": MODEL_DIR / "ann_slp_pca.keras",
    "ANN-MLP + PCA": MODEL_DIR / "ann_mlp_pca.keras",
}


# ==========================================
# 4. Load preprocessing and models
# ==========================================

@st.cache_resource
def load_assets():

    prep = joblib.load(PREPROCESSING_FILE)

    models = {}

    for name, path in MODEL_FILES.items():

        if path.exists():
            models[name] = tf.keras.models.load_model(
                path,
                compile=False
            )

    return prep, models


# ==========================================
# 5. Check required files
# ==========================================

st.title("🎀 Breast Cancer Prediction")
st.caption("Neural Network Classification")

if not PREPROCESSING_FILE.exists():

    st.error("preprocessing.joblib was not found.")

    st.info(f"Expected location: {PREPROCESSING_FILE}")

    st.stop()


missing_models = [
    str(path)
    for path in MODEL_FILES.values()
    if not path.exists()
]

if missing_models:

    st.error("Some trained model files are missing:")

    for path in missing_models:
        st.write(path)

    st.stop()


# ==========================================
# 6. Load assets
# ==========================================

try:

    prep, models = load_assets()

except Exception as e:

    st.error("Could not load the models or preprocessing files.")

    st.exception(e)

    st.stop()


# ==========================================
# 7. Get preprocessing objects
# ==========================================

feature_names = list(prep["feature_names"])

if len(feature_names) != 30:

    st.error(
        f"Expected 30 features, but found {len(feature_names)}."
    )

    st.stop()


scaler = prep["scaler"]
pca = prep.get("pca")

medians = prep.get("feature_medians", {})


# ==========================================
# 8. Model selection
# ==========================================

model_name = st.selectbox(
    "Choose Neural Network Model",
    list(models.keys())
)


# ==========================================
# 9. Input features
# ==========================================

st.subheader("Enter all 30 features")

st.caption(
    "Enter the measurements in the same units "
    "and feature order used in your dataset."
)

with st.form("features_form"):

    values = {}

    columns = st.columns(3)

    for index, feature in enumerate(feature_names):

        with columns[index % 3]:

            values[feature] = st.number_input(
                feature.replace("_", " ").title(),
                value=float(medians.get(feature, 0.0)),
                format="%.5f",
                key=f"input_{feature}"
            )

    st.markdown("---")

    actual_diagnosis = st.selectbox(
        "Actual diagnosis (optional)",
        [
            "Not known",
            "Malignant (M)",
            "Benign (B)"
        ]
    )

    predict = st.form_submit_button(
        "🌸 Predict",
        use_container_width=True
    )


# ==========================================
# 10. Prediction
# ==========================================

if predict:

    try:

        input_df = pd.DataFrame(
            [[values[f] for f in feature_names]],
            columns=feature_names
        )

        # Standardization
        scaled = scaler.transform(input_df).astype("float32")

        # PCA if selected
        if "PCA" in model_name:

            if pca is None:

                st.error("PCA transformer is missing.")

                st.stop()

            model_input = pca.transform(scaled).astype("float32")

        else:

            model_input = scaled

        # Model prediction
        prediction_output = models[model_name].predict(
            model_input,
            verbose=0
        )

        probability_benign = float(
            np.asarray(prediction_output).reshape(-1)[0]
        )

        probability_benign = np.clip(
            probability_benign, 0, 1
        )

        probability_malignant = 1.0 - probability_benign

        # Target mapping: M = 0, B = 1
        predicted = (
            "Benign (B)"
            if probability_benign >= 0.5
            else "Malignant (M)"
        )

        predicted_code = (
            1 if probability_benign >= 0.5 else 0
        )

        # Display result
        st.subheader("Prediction Result")

        st.markdown(
            f"""
            <div class="result">
                <h3>{predicted}</h3>
                <b>Selected Model:</b> {model_name}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write(
            f"**Benign Probability:** {probability_benign:.2%}"
        )

        st.progress(probability_benign)

        st.write(
            f"**Malignant Probability:** {probability_malignant:.2%}"
        )

        st.progress(probability_malignant)

        # Compare with actual diagnosis
        if actual_diagnosis != "Not known":

            actual_code = (
                0 if actual_diagnosis.startswith("Malignant") else 1
            )

            if actual_code == predicted_code:

                st.success("Correct prediction ✓")

            else:

                st.warning("Incorrect prediction")

        else:

            st.info(
                "Enter the confirmed diagnosis to compare "
                "the prediction with the actual result."
            )

    except Exception as e:

        st.error("An error occurred during prediction.")

        st.exception(e)


# ==========================================
# 11. Disclaimer
# ==========================================

st.caption(
    "For educational use only. "
    "This model is not a medical diagnostic tool."
)
