import os
import pickle
import numpy as np
import sklearn
import streamlit as st

try:
    import joblib
except ImportError:  # pragma: no cover
    joblib = None

st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="centered",
)

st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(circle at 12% 18%, rgba(59, 130, 246, 0.14), transparent 38%),
                radial-gradient(circle at 88% 82%, rgba(14, 165, 233, 0.14), transparent 42%),
                linear-gradient(180deg, #f8fafc 0%, #eef2f7 100%);
        }

        .hero-card {
            background: rgba(255, 255, 255, 0.92);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 20px;
            padding: 24px 28px;
            margin-bottom: 20px;
            box-shadow:
                0 20px 45px -15px rgba(15, 23, 42, 0.16),
                0 6px 16px -6px rgba(37, 99, 235, 0.12);
            transition: transform 0.25s ease, box-shadow 0.25s ease;
        }

        .hero-card:hover {
            transform: translateY(-2px);
            box-shadow:
                0 26px 55px -15px rgba(15, 23, 42, 0.20),
                0 10px 22px -6px rgba(37, 99, 235, 0.18);
        }

        .hero-title {
            margin: 0 0 6px 0;
            font-size: 1.85rem;
            font-weight: 800;
            color: #0f172a;
            letter-spacing: -0.02em;
        }

        .hero-sub {
            margin: 0;
            color: #475569;
            font-size: 0.96rem;
        }

        .badge {
            display: inline-block;
            margin-top: 12px;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #1d4ed8;
            background: #eff6ff;
            border: 1px solid #bfdbfe;
            box-shadow: 0 4px 10px rgba(37, 99, 235, 0.12);
        }

        div[data-testid="stForm"] {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 20px;
            padding: 24px;
            box-shadow:
                0 18px 40px -16px rgba(15, 23, 42, 0.14),
                inset 0 1px 0 rgba(255, 255, 255, 0.9);
        }

        .stButton > button,
        div[data-testid="stFormSubmitButton"] > button {
            width: 100%;
            border: none;
            border-radius: 12px;
            padding: 0.72rem 1.2rem;
            font-weight: 700;
            color: #ffffff !important;
            background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
            box-shadow:
                0 12px 24px -8px rgba(37, 99, 235, 0.55),
                0 4px 10px -4px rgba(15, 23, 42, 0.2);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }

        .stButton > button:hover,
        div[data-testid="stFormSubmitButton"] > button:hover {
            transform: translateY(-1px);
            box-shadow:
                0 16px 30px -8px rgba(37, 99, 235, 0.68),
                0 6px 14px -4px rgba(15, 23, 42, 0.25);
        }

        .result-approved {
            background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
            color: #065f46;
            border: 1px solid #6ee7b7;
            border-radius: 18px;
            padding: 20px 24px;
            margin-top: 18px;
            box-shadow: 0 16px 34px -12px rgba(16, 185, 129, 0.42);
            animation: popIn 0.28s ease-out;
        }

        .result-rejected {
            background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
            color: #991b1b;
            border: 1px solid #fca5a5;
            border-radius: 18px;
            padding: 20px 24px;
            margin-top: 18px;
            box-shadow: 0 16px 34px -12px rgba(239, 68, 68, 0.38);
            animation: popIn 0.28s ease-out;
        }

        @keyframes popIn {
            from { opacity: 0; transform: translateY(8px) scale(0.99); }
            to { opacity: 1; transform: translateY(0) scale(1); }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _resolve_model_path() -> str:
    base_dir = os.path.dirname(__file__)
    for candidate in ("decision.pkl", "decision_2.pkl"):
        path = os.path.join(base_dir, candidate)
        if os.path.exists(path):
            return path
    return os.path.join(base_dir, "decision.pkl")


@st.cache_resource
def load_model():
    model_path = _resolve_model_path()
    if not os.path.exists(model_path):
        return None, f"Model file not found at {model_path}"

    # Try joblib first if available, then standard pickle
    loaders = []
    if joblib is not None:
        loaders.append(("joblib", lambda p: joblib.load(p)))

    def _pickle_load(p):
        with open(p, "rb") as f:
            return pickle.load(f)

    loaders.append(("pickle", _pickle_load))

    last_error = None
    for name, loader in loaders:
        try:
            loaded = loader(model_path)
            return loaded, None
        except Exception as exc:  # noqa: BLE001
            last_error = f"{name} failed: {type(exc).__name__}: {exc}"

    return None, last_error


model, load_error = load_model()

st.markdown(
    f"""
    <div class="hero-card">
        <h1 class="hero-title">Loan Approval Predictor</h1>
        <p class="hero-sub">Interactive inference using <code>decision.pkl</code> (DecisionTreeClassifier).</p>
        <span class="badge">Runtime scikit-learn {sklearn.__version__} • NumPy {np.__version__}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if load_error or model is None:
    st.error("Could not load `decision.pkl` due to a serialization/version mismatch.")
    st.code(load_error or "Unknown load error", language="text")
    st.info(
        "Fix: Ensure `requirements.txt` pins `scikit-learn==1.6.1` and `numpy==2.1.3` (matching `_sklearn_version: 1.6.1`), "
        "then click **Manage app -> Clear cache / Reboot app** in Streamlit Cloud."
    )
    st.stop()

with st.form("loan_form"):
    col1, col2 = st.columns(2)

    with col1:
        no_of_dependents = st.number_input("Number of Dependents", min_value=0, max_value=20, value=2, step=1)
        education = st.selectbox(
            "Education (Encoded)",
            options=[1, 0],
            format_func=lambda x: "Graduate (1)" if x == 1 else "Not Graduate (0)",
        )
        self_employed = st.selectbox(
            "Self Employed (Encoded)",
            options=[0, 1],
            format_func=lambda x: "No (0)" if x == 0 else "Yes (1)",
        )
        income_annum = st.number_input("Annual Income", min_value=0.0, value=9600000.0, step=100000.0)
        loan_amount = st.number_input("Loan Amount", min_value=0.0, value=29900000.0, step=100000.0)

    with col2:
        cibil_score = st.number_input("CIBIL Score", min_value=0, max_value=950, value=778, step=1)
        residential_assets_value = st.number_input("Residential Assets Value", min_value=0.0, value=2400000.0, step=100000.0)
        commercial_assets_value = st.number_input("Commercial Assets Value", min_value=0.0, value=17600000.0, step=100000.0)
        luxury_assets_value = st.number_input("Luxury Assets Value", min_value=0.0, value=22700000.0, step=100000.0)
        bank_asset_value = st.number_input("Bank Asset Value", min_value=0.0, value=8000000.0, step=100000.0)

    submitted = st.form_submit_button("Predict Loan Status")

if submitted:
    features = np.array(
        [[
            no_of_dependents,
            education,
            self_employed,
            income_annum,
            loan_amount,
            cibil_score,
            residential_assets_value,
            commercial_assets_value,
            luxury_assets_value,
            bank_asset_value,
        ]],
        dtype=np.float64,
    )

    pred_label = str(model.predict(features)[0]).strip()
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        confidence = round(float(np.max(proba)) * 100, 2)

    is_approved = pred_label.lower() == "approved"
    box_class = "result-approved" if is_approved else "result-rejected"
    conf_text = (
        f"<div style='margin-top:4px;font-size:0.95rem;'>Leaf confidence: <b>{confidence}%</b></div>"
        if confidence is not None
        else ""
    )

    st.markdown(
        f"""
        <div class="{box_class}">
            <div style="font-size:1.25rem;font-weight:800;">Prediction: {pred_label}</div>
            {conf_text}
        </div>
        """,
        unsafe_allow_html=True,
    )
