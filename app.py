import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Wine Quality Predictor",
    page_icon="🍷",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "wine_quality_rf.pkl"

FEATURES = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol"
]

# Typical starting values for the red-wine dataset.
# These are editable inputs, not values used to train the model.
DEFAULT_VALUES = {
    "fixed acidity": 7.4,
    "volatile acidity": 0.70,
    "citric acid": 0.00,
    "residual sugar": 1.9,
    "chlorides": 0.076,
    "free sulfur dioxide": 11.0,
    "total sulfur dioxide": 34.0,
    "density": 0.9978,
    "pH": 3.51,
    "sulphates": 0.56,
    "alcohol": 9.4
}

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

st.title("🍷 Wine Quality Predictor")
st.write(
    "Enter the chemical properties of a red wine sample "
    "to predict its quality using a trained Random Forest classifier."
)

if not MODEL_PATH.exists():
    st.error(
        "Model file not found. Place wine_quality_rf.pkl in the same "
        "folder as app.py."
    )
    st.stop()

try:
    model = load_model()
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

tab_single, tab_csv = st.tabs(["Single prediction", "Test multiple samples (CSV)"])

# -----------------------------
# Single sample prediction
# -----------------------------
with tab_single:
    st.subheader("Enter wine characteristics")
    st.caption("All 11 fields are required. You can edit the example values.")

    with st.form("single_prediction_form"):
        columns = st.columns(3)
        values = {}

        for index, feature in enumerate(FEATURES):
            with columns[index % 3]:
                values[feature] = st.number_input(
                    feature.title(),
                    value=float(DEFAULT_VALUES[feature]),
                    format="%.5f" if feature == "density" else "%.3f",
                    key=f"single_{feature}"
                )

        submitted = st.form_submit_button(
            "Predict wine quality",
            type="primary",
            use_container_width=True
        )

    if submitted:
        input_df = pd.DataFrame([values], columns=FEATURES)

        try:
            prediction = model.predict(input_df)[0]
            st.success(f"Predicted wine quality: {prediction}")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_df)[0]
                probability_df = pd.DataFrame({
                    "Quality": model.classes_,
                    "Probability (%)": probabilities * 100
                }).sort_values("Probability (%)", ascending=False)

                st.subheader("Prediction probabilities")
                st.bar_chart(
                    probability_df.set_index("Quality")["Probability (%)"]
                )
                st.dataframe(
                    probability_df.style.format({
                        "Probability (%)": "{:.2f}%"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

            st.info(
                "This is a model prediction, not a laboratory measurement "
                "or a guarantee of perceived wine quality."
            )
        except Exception as error:
            st.error(f"Prediction failed: {error}")

# -----------------------------
# Batch CSV prediction
# -----------------------------
with tab_csv:
    st.subheader("Upload a CSV file")
    st.write(
        "Upload a CSV containing the 11 chemical feature columns. "
        "An existing quality column is optional and will not be used "
        "to generate predictions."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        key="batch_csv"
    )

    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)

            missing_features = [
                feature for feature in FEATURES
                if feature not in uploaded_df.columns
            ]

            if missing_features:
                st.error(
                    "The CSV is missing these required columns: "
                    + ", ".join(missing_features)
                )
            elif uploaded_df.empty:
                st.warning("The uploaded CSV contains no rows.")
            else:
                input_batch = uploaded_df[FEATURES].copy()

                for feature in FEATURES:
                    input_batch[feature] = pd.to_numeric(
                        input_batch[feature], errors="coerce"
                    )

                if input_batch.isnull().any().any():
                    st.error(
                        "Some feature values are missing or non-numeric. "
                        "Please correct the CSV and upload it again."
                    )
                else:
                    st.write("Preview of uploaded data:")
                    st.dataframe(uploaded_df.head(), use_container_width=True)

                    if st.button(
                        "Predict all rows",
                        type="primary",
                        use_container_width=True
                    ):
                        batch_predictions = model.predict(input_batch)

                        results_df = uploaded_df.copy()
                        results_df["Predicted Quality"] = batch_predictions

                        st.success(
                            f"Predictions generated for "
                            f"{len(results_df)} samples."
                        )
                        st.subheader("Prediction results")
                        st.dataframe(
                            results_df,
                            use_container_width=True
                        )

                        csv_data = results_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "Download predictions as CSV",
                            data=csv_data,
                            file_name="wine_quality_predictions.csv",
                            mime="text/csv"
                        )

        except Exception as error:
            st.error(f"Could not process the CSV: {error}")

st.divider()
st.caption(
    "Model: Random Forest Classifier | "
    "Input features: 11 | Dataset: Red Wine Quality"
)
