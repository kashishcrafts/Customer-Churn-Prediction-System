"""Smoke tests for the shipped artifacts and the prediction module."""

import os

import pytest

from src.predict import ARTIFACT_PATHS, feature_importance, predict_customer


@pytest.fixture(scope="module")
def artifacts():
    from src.predict import load_artifacts

    return load_artifacts()


def test_artifact_files_exist():
    for path in ARTIFACT_PATHS.values():
        assert os.path.exists(path), f"missing artifact: {path}"


def test_feature_order_matches_model(artifacts):
    model = artifacts["model"]
    feature_names = artifacts["feature_names"]
    assert len(feature_names) == model.n_features_in_


def test_prediction_with_shipped_model(artifacts):
    # Mid-range customer: 12 months, month-to-month, no add-ons.
    row = [12, 90.0, 1080.0, 4000] + [0.0] * 27
    label, probability = predict_customer(row, artifacts)
    assert label in ("Churn", "Stay")
    assert 0.0 <= probability <= 1.0


def _normalize(name):
    # Feature names mix spaces and underscores (for example "Internet
    # Service_Fiber optic"), so compare both sides stripped of separators.
    return name.replace(" ", "").replace("_", "").lower()


def test_feature_importance_matches_model_coefficients(artifacts):
    importance = feature_importance(artifacts)
    model = artifacts["model"]
    feature_names = artifacts["feature_names"]

    assert not importance.empty
    assert set(importance.columns) == {"Feature", "Magnitude", "Role"}

    coefs = {_normalize(name): value for name, value in zip(feature_names, model.coef_[0])}
    for _, row in importance.iterrows():
        key = _normalize(row["Feature"])
        assert key in coefs
        expected = abs(coefs[key])
        assert row["Magnitude"] == pytest.approx(expected)
        assert row["Role"] == (
            "Increases churn" if coefs[key] > 0 else "Lowers churn"
        )
