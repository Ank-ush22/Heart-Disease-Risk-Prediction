# app/app.py
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import os

from sklearn.base import BaseEstimator, TransformerMixin

class ClevelandPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.dummy_cols = [
            "cp_atypical angina", "cp_non-anginal", "cp_typical angina",
            "restecg_normal", "restecg_st-t abnormality"
        ]
        self.feature_order = [
            "age", "sex", "trestbps", "chol", "fbs", "thalch", "exang", "oldpeak"
        ] + self.dummy_cols

    def fit(self, X, y=None):
        return self

    def _ensure_bool_int(self, series):
        return series.map(lambda v: 1 if (str(v).lower() in ("true","1","1.0")) else 0)

    def transform(self, X):
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        elif isinstance(X, (list, tuple)) and not isinstance(X[0], (list, tuple, dict, np.ndarray)):
            raise ValueError("Pass a dict or DataFrame with named columns.")
        elif isinstance(X, (list, tuple, np.ndarray)) and len(X) > 0 and isinstance(X[0], (dict,)):
            X = pd.DataFrame(X)
        elif not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        df = X.copy()

        for c in ["id", "dataset", "num", "target"]:
            if c in df.columns:
                df = df.drop(columns=[c])

        if "sex" in df.columns:
            df["sex"] = df["sex"].map({"Male": 1, "Female": 0})
            df["sex"] = df["sex"].fillna(df["sex"])

        if "fbs" in df.columns:
            df["fbs"] = self._ensure_bool_int(df["fbs"])
        if "exang" in df.columns:
            df["exang"] = self._ensure_bool_int(df["exang"])

        for col in ["cp", "restecg"]:
            if col in df.columns:
                dummies = pd.get_dummies(df[col], prefix=col)
                if col == "cp":
                    rename_map = {
                        f"{col}_atypical angina": "cp_atypical angina",
                        f"{col}_non-anginal": "cp_non-anginal",
                        f"{col}_typical angina": "cp_typical angina"
                    }
                else:
                    rename_map = {
                        f"{col}_normal": "restecg_normal",
                        f"{col}_st-t abnormality": "restecg_st-t abnormality",
                        f"{col}_lv hypertrophy": "restecg_lv hypertrophy"
                    }
                dummies = dummies.rename(columns=rename_map)
                df = pd.concat([df.drop(columns=[col]), dummies], axis=1)

        for c in self.dummy_cols:
            if c not in df.columns:
                df[c] = 0

        for num_col in ["age", "trestbps", "chol", "thalch", "oldpeak"]:
            if num_col not in df.columns:
                raise ValueError(f"Missing required numeric input column: '{num_col}'")
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

        df_final = df.reindex(columns=self.feature_order, fill_value=0)

        medians = {
            "age": 54.0, "sex": 1, "trestbps": 130.0, "chol": 233.0,
            "fbs": 0, "thalch": 150.0, "exang": 0, "oldpeak": 1.0,
            "cp_atypical angina": 0, "cp_non-anginal": 0, "cp_typical angina": 0,
            "restecg_normal": 0, "restecg_st-t abnormality": 0
        }
        for c in df_final.columns:
            if df_final[c].isnull().any():
                df_final[c] = df_final[c].fillna(medians.get(c, 0))

        return df_final.values

st.set_page_config(page_title="Heart Disease Risk Demo", layout="centered")

st.title("Heart Disease Risk — Demo")
st.markdown(
    "Enter the patient's clinical information below and click **Predict**. "
    "**Note:** This is a research prototype — **not** a diagnostic tool."
)

MODEL_PATH = os.path.join("models", "final_pipeline.pkl")

@st.cache_resource
def load_pipeline(path=MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Pipeline file not found at: {path}")
    return joblib.load(path)

# Load model pipeline
try:
    pipeline = load_pipeline()
except Exception as e:
    st.error(f"Could not load model pipeline: {e}")
    st.stop()

st.sidebar.header("Input options")
st.sidebar.markdown("You can change defaults and click Predict on the main page.")

# ---- Input widgets ----
with st.form("input_form"):
    st.subheader("Patient information")

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=54)
        sex = st.selectbox("Sex", options=["Male", "Female"])
        trestbps = st.number_input("Resting blood pressure (trestbps)", min_value=50, max_value=250, value=130)
        chol = st.number_input("Serum cholesterol (mg/dl)", min_value=50, max_value=600, value=233)
    with col2:
        fbs = st.checkbox("Fasting blood sugar > 120 mg/dl (fbs)", value=False)
        thalch = st.number_input("Maximum heart rate achieved (thalch)", min_value=50, max_value=250, value=150)
        exang = st.checkbox("Exercise induced angina (exang)", value=False)
        oldpeak = st.number_input("ST depression induced by exercise relative to rest (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)

    st.markdown("**Chest pain type (cp)**")
    cp = st.selectbox("Chest pain type", options=[
        "typical angina",
        "atypical angina",
        "non-anginal",
        "asymptomatic"
    ], index=3)

    st.markdown("**Resting electrocardiographic results (restecg)**")
    restecg = st.selectbox("Resting ECG", options=[
        "lv hypertrophy",
        "normal",
        "st-t abnormality"
    ], index=1)

    submitted = st.form_submit_button("Predict")

if submitted:
    # Build input dict expected by our preprocessor
    input_dict = {
        "age": age,
        "sex": sex,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "thalch": thalch,
        "exang": exang,
        "oldpeak": oldpeak,
        "cp": cp,
        "restecg": restecg
    }

    # Convert booleans to forms pipeline expects (preprocessor handles these, but keep consistent)
    input_df = pd.DataFrame([input_dict])

    try:
        proba = pipeline.predict_proba(input_df)[:, 1][0]
        pred = pipeline.predict(input_df)[0]
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    st.subheader("Prediction")
    st.metric(label="Predicted probability of heart disease", value=f"{proba:.3f}")
    risk_label = "HIGH risk" if proba >= 0.5 else "LOW risk"
    st.write(f"Risk label (threshold 0.5): **{risk_label}**")
    st.write("Predicted class:", int(pred))

    st.subheader("Input summary")
    st.table(input_df.T.rename(columns={0: "value"}))

    st.markdown("---")
    st.subheader("Important notes & limitations")
    st.write(
        "- This model was trained on the UCI Cleveland dataset and is a **research prototype**.\n"
        "- Not clinically validated. Do **not** use for medical decision making.\n"
        "- Model performance and calibration are reported in the README (include your ROC AUC, Brier score).\n"
        "- For deployment, run formal validation and get regulatory approval.\n"
    )

    # Optionally allow user to download input as CSV
    csv = input_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download input (CSV)", data=csv, file_name="input_heart_sample.csv", mime="text/csv")

st.markdown("<small>Built for demo & resume purposes. Keep honest in README.</small>", unsafe_allow_html=True)
