"""Model artifact loading and prediction behaviour."""
import joblib
import numpy as np
import pytest

from src.model_artifact import REQUIRED_KEYS, load_artifact, predict_churn
from src.train_model import FEATURE_COLUMNS, SELECTED_THRESHOLD


def test_artifact_contains_required_metadata(artifact):
    assert REQUIRED_KEYS <= set(artifact)
    assert artifact["model_name"] == "Logistic Regression"
    assert artifact["threshold"] == SELECTED_THRESHOLD == 0.30
    assert list(artifact["feature_columns"]) == FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == 19


def test_artifact_model_is_the_logistic_regression_pipeline(artifact):
    steps = artifact["model"].named_steps
    assert set(steps) == {"preprocessor", "classifier"}
    assert type(steps["classifier"]).__name__ == "LogisticRegression"


def test_recorded_test_metrics_are_plausible(artifact):
    m = artifact["metrics"]["test_at_threshold"]
    assert m["threshold"] == artifact["threshold"]
    assert 0.80 <= m["roc_auc"] <= 0.90
    assert m["tp"] + m["fn"] + m["tn"] + m["fp"] == artifact["metrics"]["n_test"]


def test_missing_artifact_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.train_model"):
        load_artifact(tmp_path / "missing.joblib")


def test_outdated_artifact_is_rejected(tmp_path, artifact):
    old_style = {k: artifact[k] for k in ("model", "threshold", "model_name", "feature_columns")}
    path = tmp_path / "old.joblib"
    joblib.dump(old_style, path)
    with pytest.raises(ValueError, match="outdated"):
        load_artifact(path)


def test_high_risk_customer_is_classified_as_churn(artifact, to_df, high_risk_customer):
    probability, will_churn = predict_churn(artifact, to_df(high_risk_customer))
    assert probability >= 0.5
    assert will_churn


def test_low_risk_customer_is_classified_as_staying(artifact, to_df, low_risk_customer):
    probability, will_churn = predict_churn(artifact, to_df(low_risk_customer))
    assert probability < 0.10
    assert not will_churn


class FixedProbabilityModel:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        return np.array([[1 - self.p, self.p]])


@pytest.mark.parametrize("probability,expected", [
    (0.2999, False),   # just below the threshold -> stay
    (0.30, True),      # exactly at the threshold -> churn (>=)
    (0.45, True),      # below the default 0.5 but above 0.30 -> churn
])
def test_threshold_is_applied_with_greater_or_equal(probability, expected):
    artifact = {"model": FixedProbabilityModel(probability), "threshold": 0.30}
    p, will_churn = predict_churn(artifact, None)
    assert p == pytest.approx(probability)
    assert will_churn is expected
