import pickle
import warnings
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 100%);
            padding: 1.75rem 2rem;
            border-radius: 16px;
            color: #ffffff;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.15);
        }
        .main-header h1 { margin: 0; font-size: 2rem; font-weight: 700; }
        .main-header p { margin: 0.4rem 0 0; opacity: 0.9; font-size: 1rem; }
        @keyframes popIn {
            0% { transform: scale(0.94); opacity: 0; }
            70% { transform: scale(1.02); opacity: 1; }
            100% { transform: scale(1); opacity: 1; }
        }
        @keyframes pulseGlow {
            0% { box-shadow: 0 0 0 0 rgba(37, 99, 235, 0.55); }
            70% { box-shadow: 0 0 0 14px rgba(37, 99, 235, 0); }
            100% { box-shadow: 0 0 0 0 rgba(37, 99, 235, 0); }
        }
        .result-card {
            padding: 1.5rem;
            border-radius: 14px;
            animation: popIn 0.45s ease-out;
            margin-top: 1rem;
        }
        .approved-card {
            background: #ecfdf5;
            border: 2px solid #10b981;
            color: #065f46;
        }
        .rejected-card {
            background: #fef2f2;
            border: 2px solid #ef4444;
            color: #991b1b;
        }
        div.stButton > button[kind="primary"] {
            width: 100%;
            padding: 0.75rem 1.25rem;
            font-size: 1.05rem;
            font-weight: 600;
            border-radius: 10px;
            animation: pulseGlow 2.2s infinite;
            transition: transform 0.15s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-2px);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def resolve_model_path() -> Path | None:
    for candidate in ("decision.pkl", "model.pkl"):
        p = Path(candidate)
        if p.exists():
            return p
    return None


@st.cache_resource
def load_model(path_str: str):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with open(path_str, "rb") as f:
            estimator = pickle.load(f)
    msgs = [str(w.message) for w in caught]
    return estimator, msgs


model_path = resolve_model_path()

st.markdown(
    """
    <div class="main-header">
        <h1>🏦 Loan Approval Predictor</h1>
        <p>Decision Tree Classifier deployment · Enter applicant & asset details to estimate approval</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if model_path is None:
    st.error("Neither `decision.pkl` nor `model.pkl` was found next to `app.py`.")
    st.stop()

try:
    model, warn_msgs = load_model(str(model_path))
except Exception as exc:
    st.error(f"Failed to unpickle `{model_path.name}`: {exc}")
    st.stop()

with st.sidebar:
    st.header("Model Info")
    st.write(f"**File:** `{model_path.name}`")
    st.write(f"**Estimator:** `{type(model).__name__}`")
    st.write(f"**Saved sklearn:** `{getattr(model, '_sklearn_version', 'unknown')}`")
    for m in warn_msgs:
        st.caption(f"⚠️ {m}")
    st.divider()
    st.subheader("Categorical Encoding")
    st.caption("Match the exact mapping used when training.")
    education_map = {
        "Graduate": st.number_input("Graduate code", value=1, step=1),
        "Not Graduate": st.number_input("Not Graduate code", value=0, step=1),
    }
    employed_map = {
        "Yes": st.number_input("Self-Employed (Yes) code", value=1, step=1),
        "No": st.number_input("Self-Employed (No) code", value=0, step=1),
    }

with st.form("loan_form"):
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.subheader("Applicant Profile")
        no_of_dependents = st.number_input("Dependents", min_value=0, max_value=20, value=2, step=1)
        education_label = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed_label = st.selectbox("Self Employed", ["No", "Yes"])
        income_annum = st.number_input("Annual Income", min_value=0.0, value=8000000.0, step=100000.0)
        loan_amount = st.number_input("Loan Amount", min_value=0.0, value=20000000.0, step=100000.0)
        cibil_score = st.slider("CIBIL Score", min_value=300, max_value=900, value=750, step=1)

    with col2:
        st.subheader("Assets Valuation")
        residential_assets_value = st.number_input(
            "Residential Assets Value", min_value=0.0, value=5000000.0, step=100000.0
        )
        commercial_assets_value = st.number_input(
            "Commercial Assets Value", min_value=0.0, value=2000000.0, step=100000.0
        )
        luxury_assets_value = st.number_input(
            "Luxury Assets Value", min_value=0.0, value=1500000.0, step=100000.0
        )
        bank_asset_value = st.number_input(
            "Bank Asset Value", min_value=0.0, value=3000000.0, step=100000.0
        )

    submitted = st.form_submit_button("✨ Predict Loan Status", type="primary")

if submitted:
    feature_order = list(
        getattr(
            model,
            "feature_names_in_",
            [
                "no_of_dependents",
                "education",
                "self_employed",
                "income_annum",
                "loan_amount",
                "cibil_score",
                "residential_assets_value",
                "commercial_assets_value",
                "luxury_assets_value",
                "bank_asset_value",
            ],
        )
    )

    input_row = {
        "no_of_dependents": no_of_dependents,
        "education": education_map[education_label],
        "self_employed": employed_map[self_employed_label],
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value,
    }

    X_input = pd.DataFrame([[input_row[col] for col in feature_order]], columns=feature_order)

    with st.spinner("Evaluating decision tree paths..."):
        prediction = str(model.predict(X_input)[0]).strip()
        proba = model.predict_proba(X_input)[0] if hasattr(model, "predict_proba") else None

    st.toast(f"Prediction complete: {prediction}", icon="⚡")

    if prediction.lower() == "approved":
        st.balloons()
        st.markdown(
            """
            <div class="result-card approved-card">
                <h3>✅ Loan Approved</h3>
                <p>The decision tree model predicts this application is likely to be approved.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="result-card rejected-card">
                <h3>❌ Loan Rejected</h3>
                <p>The decision tree model predicts this application is likely to be rejected.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if proba is not None and hasattr(model, "classes_"):
        st.markdown("#### Class Confidence")
        cols = st.columns(len(model.classes_))
        for idx, (cls, score) in enumerate(zip(model.classes_, proba)):
            cols[idx].metric(label=str(cls).strip(), value=f"{score * 100:.1f}%")
