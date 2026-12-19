"""Load the trained churn artifacts and score a single customer.

The Streamlit app inlines the same encoding logic so it can bind directly
to its widgets. This module exists so the model stays usable from the
command line and from other scripts.
"""

import joblib
import pandas as pd

ARTIFACT_PATHS = {
    "model": "models/churn_model.pkl",
    "scaler": "models/scaler.pkl",
    "feature_names": "models/feature_names.pkl",
}


def load_artifacts():
    return {name: joblib.load(path) for name, path in ARTIFACT_PATHS.items()}


def predict_customer(customer_row, artifacts=None):
    """Return (label, churn_probability) for one raw feature row."""
    if artifacts is None:
        artifacts = load_artifacts()

    row_df = pd.DataFrame([customer_row], columns=artifacts["feature_names"])
    scaled = artifacts["scaler"].transform(row_df)

    prediction = artifacts["model"].predict(scaled)[0]
    probability = float(artifacts["model"].predict_proba(scaled)[0][1])
    return ("Churn" if prediction == 1 else "Stay"), probability


if __name__ == "__main__":
    # A mid-range sample: 12 months tenure, no add-ons, month-to-month.
    sample_customer = [12, 90.0, 1080.0, 4000] + [0.0] * 27
    label, probability = predict_customer(sample_customer)
    print(f"Sample customer: {label} with {probability:.1%} churn probability")
