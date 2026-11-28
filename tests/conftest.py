import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model_artifact import MODEL_PATH, load_artifact  # noqa: E402


@pytest.fixture(scope="session")
def artifact():
    if not MODEL_PATH.exists():
        pytest.skip("Model artifact not found; run python -m src.train_model")
    return load_artifact()[0]


@pytest.fixture(scope="session")
def feature_columns(artifact):
    return list(artifact["feature_columns"])


@pytest.fixture
def valid_customer():
    """A realistic, internally consistent customer (TotalCharges = tenure x MonthlyCharges)."""
    return {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 70.0, "TotalCharges": 840.0,
    }


@pytest.fixture
def high_risk_customer():
    """New fiber customer, month-to-month, electronic check, no support add-ons."""
    return {
        "gender": "Male", "SeniorCitizen": 1, "Partner": "No", "Dependents": "No",
        "tenure": 1, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 95.0, "TotalCharges": 95.0,
    }


@pytest.fixture
def low_risk_customer():
    """Long-tenure two-year DSL customer with support add-ons and automatic payment."""
    return {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
        "tenure": 70, "PhoneService": "Yes", "MultipleLines": "Yes",
        "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
        "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)", "MonthlyCharges": 65.0,
        "TotalCharges": 4550.0,
    }


@pytest.fixture
def to_df(feature_columns):
    def _to_df(customer):
        return pd.DataFrame([customer], columns=feature_columns)
    return _to_df
