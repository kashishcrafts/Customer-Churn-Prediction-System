import os
from datetime import datetime

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from glass_theme import COOL, EMBER, apply_theme, style_chart
from src.predict import feature_importance

HISTORY_FILE = "predictions.csv"
HISTORY_COLUMNS = [
    "Timestamp",
    "Tenure",
    "Monthly Charges",
    "Contract",
    "Prediction",
    "Probability (%)",
]

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

MODEL_FILES = [
    "models/churn_model.pkl",
    "models/scaler.pkl",
    "models/feature_names.pkl",
]


@st.cache_resource
def load_artifacts():
    """Load the trained model, scaler, and feature order once per session."""
    try:
        return {
            "model": joblib.load("models/churn_model.pkl"),
            "scaler": joblib.load("models/scaler.pkl"),
            "feature_names": joblib.load("models/feature_names.pkl"),
        }
    except Exception as exc:
        st.error("Could not load model files: " + str(exc))
        st.stop()


# Nothing in the app works without the trained artifacts, so fail loudly.
missing_files = [path for path in MODEL_FILES if not os.path.exists(path)]
if missing_files:
    st.error("Missing model file(s): " + ", ".join(missing_files))
    st.error("Train the model first, then rerun the app.")
    st.stop()

artifacts = load_artifacts()
model = artifacts["model"]
scaler = artifacts["scaler"]
feature_names = artifacts["feature_names"]

if len(feature_names) != model.n_features_in_:
    st.error("The feature list does not line up with the trained model. Retrain and ship matching files.")
    st.stop()

# ---------------------------------------------------------------------------
# Styling: the glass theme shared with my other apps.
# ---------------------------------------------------------------------------
apply_theme()

# ---------------------------------------------------------------------------
# Sidebar: what the app is running under.
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("**Dashboard menu**")
    st.markdown("---")
    st.write("Model: Logistic Regression")
    st.write("Accuracy: 80.67%")
    st.write("ROC-AUC: 84.29%")
    st.write("Customers in dataset: 7043")
    st.write("Churn rate: 26.5%")
    st.markdown("---")
    st.caption(
        "The goal is to spot at-risk customers early so retention "
        "efforts can be targeted where they matter."
    )

# ---------------------------------------------------------------------------
# Hero + headline metrics
# ---------------------------------------------------------------------------
st.title("Who is about to leave?")
st.markdown(
    '<p class="lede">Describe a telecom customer and see how likely they are to cancel, and why.</p>',
    unsafe_allow_html=True,
)

metric_cols = st.columns(4)
metric_cols[0].metric("Accuracy", "80.67%")
metric_cols[1].metric("ROC-AUC", "84.29%")
metric_cols[2].metric("Customers", "7043")
metric_cols[3].metric("Churn rate", "26.5%")

st.markdown("---")

# ---------------------------------------------------------------------------
# Input form: the feature encoding below must match models/feature_names.pkl.
# ---------------------------------------------------------------------------
st.markdown("### Customer profile")
st.caption("Fill in the details for the customer you want to score.")

left, right = st.columns(2)

with left:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior_citizen = st.selectbox("Senior citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])

with right:
    monthly_charges = st.number_input("Monthly charges", 0.0, 200.0, 70.0)
    total_charges = st.number_input("Total charges", 0.0, value=1000.0)
    cltv = st.number_input("Customer lifetime value", 0, value=4000)
    payment_method = st.selectbox(
        "Payment method",
        ["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"],
    )
    internet_service = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    phone_service = st.selectbox("Phone service", ["No", "Yes"])

service_left, service_right = st.columns(2)

with service_left:
    multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
    online_security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
    device_protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])

with service_right:
    tech_support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
    paperless_billing = st.selectbox("Paperless billing", ["No", "Yes"])


def build_feature_row():
    """Encode the widget values into the 31 positions the model expects."""
    row = [0.0] * 31
    row[0] = tenure
    row[1] = monthly_charges
    row[2] = total_charges
    row[3] = cltv

    if gender == "Male":
        row[4] = 1.0
    if senior_citizen == "Yes":
        row[5] = 1.0
    if partner == "Yes":
        row[6] = 1.0
    if dependents == "Yes":
        row[7] = 1.0
    if phone_service == "Yes":
        row[8] = 1.0

    if multiple_lines == "No phone service":
        row[9] = 1.0
    elif multiple_lines == "Yes":
        row[10] = 1.0

    if internet_service == "Fiber optic":
        row[11] = 1.0
    elif internet_service == "No":
        row[12] = 1.0

    if online_security == "No internet service":
        row[13] = 1.0
    elif online_security == "Yes":
        row[14] = 1.0

    if online_backup == "No internet service":
        row[15] = 1.0
    elif online_backup == "Yes":
        row[16] = 1.0

    if device_protection == "No internet service":
        row[17] = 1.0
    elif device_protection == "Yes":
        row[18] = 1.0

    if tech_support == "No internet service":
        row[19] = 1.0
    elif tech_support == "Yes":
        row[20] = 1.0

    if streaming_tv == "No internet service":
        row[21] = 1.0
    elif streaming_tv == "Yes":
        row[22] = 1.0

    if streaming_movies == "No internet service":
        row[23] = 1.0
    elif streaming_movies == "Yes":
        row[24] = 1.0

    if contract == "One year":
        row[25] = 1.0
    elif contract == "Two year":
        row[26] = 1.0

    if paperless_billing == "Yes":
        row[27] = 1.0

    if payment_method == "Credit card (automatic)":
        row[28] = 1.0
    elif payment_method == "Electronic check":
        row[29] = 1.0
    elif payment_method == "Mailed check":
        row[30] = 1.0

    return row


def risk_label(churn_probability):
    if churn_probability < 0.30:
        return "Low"
    if churn_probability < 0.70:
        return "Medium"
    return "High"


def append_prediction(record):
    row = pd.DataFrame([record])[HISTORY_COLUMNS]
    write_header = not (os.path.exists(HISTORY_FILE) and os.path.getsize(HISTORY_FILE) > 0)
    try:
        row.to_csv(HISTORY_FILE, mode="a", header=write_header, index=False)
    except OSError as exc:
        # History is a convenience; a failed write should not hide the score.
        st.warning("Could not save to history: " + str(exc))


predict_clicked = st.button("Predict churn", type="primary")

if predict_clicked:
    customer_row = build_feature_row()
    customer_df = pd.DataFrame([customer_row], columns=feature_names)

    customer_scaled = scaler.transform(customer_df)
    prediction = model.predict(customer_scaled)[0]
    churn_probability = float(model.predict_proba(customer_scaled)[0][1])

    append_prediction(
        {
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Tenure": tenure,
            "Monthly Charges": monthly_charges,
            "Contract": contract,
            "Prediction": "Churn" if prediction == 1 else "Stay",
            "Probability (%)": round(churn_probability * 100, 2),
        }
    )

    st.markdown("---")
    st.markdown("### Prediction result")

    result_left, result_right = st.columns(2)
    result_left.metric("Churn probability", f"{churn_probability * 100:.1f}%")
    result_right.metric("Risk level", risk_label(churn_probability))

    st.progress(churn_probability)

    if prediction == 1:
        st.error("This customer is likely to churn.")
        recommendation = (
            "Contact the customer soon. Offer a retention discount, a "
            "dedicated support contact, or a service upgrade."
        )
    else:
        st.success("This customer is likely to stay.")
        recommendation = (
            "Keep the account healthy: continue engagement, reward loyalty, "
            "and watch for changes in usage or billing."
        )

    st.markdown(f'<div class="card"><h3>Recommendation</h3><p>{recommendation}</p></div>', unsafe_allow_html=True)

st.markdown("---")

# ---------------------------------------------------------------------------
# Feature importance, always visible so the model stays explainable.
# ---------------------------------------------------------------------------
st.markdown("### What most influences churn")
st.caption("Coefficients from the shipped model for categorical features, sorted by size.")

importance_df = feature_importance(artifacts)
importance_df["Feature"] = importance_df["Feature"].str.replace("_", " ")
importance_df = importance_df.sort_values("Magnitude")

fig = px.bar(
    importance_df,
    x="Magnitude",
    y="Feature",
    color="Role",
    orientation="h",
    color_discrete_map={
        "Increases churn": EMBER,
        "Lowers churn": COOL,
    },
)
fig.update_layout(
    margin=dict(l=40, r=20, t=30, b=70),
    height=400,
    legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="right", x=1, title=None),
)

st.plotly_chart(style_chart(fig), width="stretch")

st.info(
    "Longer contracts and having dependents are the strongest churn "
    "reducers. Fiber optic internet and electronic check payment point "
    "the other way."
)

st.markdown("---")

# ---------------------------------------------------------------------------
# Prediction history
# ---------------------------------------------------------------------------
st.markdown("### Prediction history")
st.caption("The last 20 predictions made in this app.")

history_df = None
if os.path.exists(HISTORY_FILE):
    try:
        history_df = pd.read_csv(HISTORY_FILE)
    except Exception:
        # Empty or malformed history falls back to the empty state.
        history_df = None

if history_df is None or history_df.empty:
    st.info("No predictions yet. Score a customer above to build history.")
else:
    st.dataframe(history_df.tail(20), width="stretch", hide_index=True)
    st.download_button(
        "Download history as CSV",
        history_df.to_csv(index=False),
        file_name="prediction_history.csv",
        mime="text/csv",
    )

st.markdown(
    '<div class="footer">Built with Streamlit, scikit-learn, and Plotly. '
    "Predictions are estimates, not guarantees.</div>",
    unsafe_allow_html=True,
)
