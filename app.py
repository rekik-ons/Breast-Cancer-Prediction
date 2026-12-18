from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer

st.set_page_config(page_title="Breast Cancer Prediction", page_icon="🩺", layout="wide")

MODEL_PATH = Path(__file__).parent / "models" / "breast_cancer_model.joblib"


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["features"]


@st.cache_data
def load_data():
    data = load_breast_cancer(as_frame=True)
    return data.data, data.target


st.title("🩺 Breast Cancer Prediction")
st.warning("Educational project only. Not a medical tool and not for diagnosis.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Run the saving cell of the notebook first.")
    st.stop()

model, features = load_model()
X, y = load_data()

# ---------- Sidebar ----------
st.sidebar.header("Settings")

presets = {
    "Typical benign patient": X[y == 1].median(),
    "Typical malignant patient": X[y == 0].median(),
    "Median of all patients": X.median(),
}
choice = st.sidebar.selectbox("Starting values", list(presets.keys()))

threshold = st.sidebar.slider(
    "Decision threshold", 0.10, 0.90, 0.50, 0.01,
    help="A patient is flagged as malignant when the probability reaches this value. "
         "Lower values catch more malignant cases but raise more false alarms.",
)

# When the preset changes, reset all sliders to the preset values
if st.session_state.get("preset") != choice:
    st.session_state["preset"] = choice
    for f in features:
        st.session_state[f] = float(presets[choice][f])

# ---------- Inputs ----------
st.subheader("Measurements")
st.caption("Adjust the values. The prediction updates automatically.")

groups = {
    "Mean values": [f for f in features if f.startswith("mean ")],
    "Error values": [f for f in features if f.endswith(" error")],
    "Worst values": [f for f in features if f.startswith("worst ")],
}

tabs = st.tabs(list(groups.keys()))
for tab, cols in zip(tabs, groups.values()):
    with tab:
        left, right = st.columns(2)
        for i, f in enumerate(cols):
            lo, hi = float(X[f].min()), float(X[f].max())
            with (left if i % 2 == 0 else right):
                st.slider(f, lo, hi, step=(hi - lo) / 200, key=f, format="%.4g")

# ---------- Prediction ----------
patient = pd.DataFrame([{f: st.session_state[f] for f in features}])[features]
p_malignant = float(model.predict_proba(patient)[0, 0])   # class 0 = malignant

st.divider()
st.subheader("Result")

col1, col2 = st.columns([1, 2])
with col1:
    st.metric("Probability of malignant", f"{p_malignant:.1%}")
    st.progress(p_malignant)
    if p_malignant >= threshold:
        st.error(f"Flagged as MALIGNANT (threshold {threshold:.2f})")
    else:
        st.success(f"Classified as BENIGN (threshold {threshold:.2f})")

with col2:
    scaled = model.named_steps["scaler"].transform(patient)[0]
    weights = -model.named_steps["logreg"].coef_[0]          # positive = towards malignant
    contrib = pd.Series(scaled * weights, index=features)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(top.index[::-1], top.values[::-1],
            color=["tab:red" if v > 0 else "tab:blue" for v in top.values[::-1]])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("What pushes this prediction (red = towards malignant)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.caption("Model: Logistic Regression trained on the Breast Cancer Wisconsin (Diagnostic) dataset.")