"""Run app.py headlessly with Streamlit's AppTest.

The analytics data source is replaced by fixed data so these tests do not
need SQL Server; the real model artifact is used for prediction.
"""
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.dashboard_data
from conftest import PROJECT_ROOT

APP = str(PROJECT_ROOT / "app.py")


def fake_dashboard_data():
    def segment(col, names, totals, churned):
        df = pd.DataFrame({col: names, "total_customers": totals, "churned_customers": churned})
        df["churn_rate_pct"] = (100 * df.churned_customers / df.total_customers).round(2)
        return df
    return {
        "overview": {"total_customers": 100, "churned_customers": 25,
                     "churn_rate_pct": 25.0, "avg_monthly_charges": 64.5},
        "contract": segment("Contract", ["Month-to-month", "One year", "Two year"],
                            [50, 30, 20], [20, 4, 1]),
        "tenure": segment("tenure_group", ["0-6 months", "7-12 months", "13-24 months",
                                           "25-48 months", "49-72 months"],
                          [20, 20, 20, 20, 20], [10, 6, 4, 3, 2]),
        "payment": segment("PaymentMethod", ["Electronic check", "Mailed check",
                                             "Bank transfer (automatic)",
                                             "Credit card (automatic)"],
                           [40, 20, 20, 20], [15, 4, 3, 3]),
    }


@pytest.fixture(autouse=True)
def clear_streamlit_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def run_app(monkeypatch, data_fn=fake_dashboard_data):
    monkeypatch.setattr(src.dashboard_data, "get_dashboard_data", data_fn)
    return AppTest.from_file(APP, default_timeout=60).run()


def open_prediction_page(monkeypatch):
    at = run_app(monkeypatch)
    at.sidebar.radio[0].set_value("Churn Prediction").run()
    return at


def test_analytics_page_loads(monkeypatch):
    at = run_app(monkeypatch)
    assert not at.exception
    assert [m.value for m in at.metric] == ["100", "25", "25.00%", "$64.50"]
    assert [t.label for t in at.tabs] == ["Contract", "Tenure", "Payment"]


def test_analytics_page_reports_database_errors(monkeypatch):
    def broken():
        raise ConnectionError("server unreachable")
    at = run_app(monkeypatch, broken)
    assert not at.exception
    assert "server unreachable" in at.error[0].value


def test_sidebar_shows_model_details_from_artifact(monkeypatch, artifact):
    at = run_app(monkeypatch)
    sidebar_text = " ".join(c.value for c in at.sidebar.caption)
    assert artifact["model_name"] in sidebar_text
    assert f"{artifact['threshold']:.0%}" in sidebar_text


def test_prediction_page_loads(monkeypatch):
    at = open_prediction_page(monkeypatch)
    assert not at.exception
    assert at.button[0].label == "Predict churn"
    assert len(at.number_input) == 3      # tenure, monthly charges, total charges


def test_prediction_shows_result_and_explanation(monkeypatch):
    at = open_prediction_page(monkeypatch)
    at.button[0].click().run()
    assert not at.exception
    assert not at.error
    labels = [m.label for m in at.metric]
    assert labels == ["Churn probability", "Decision threshold"]
    assert "Why this prediction?" in [s.value for s in at.subheader]


def test_prediction_with_warning_still_predicts(monkeypatch):
    at = open_prediction_page(monkeypatch)
    at.number_input[0].set_value(0)          # tenure 0 with non-zero total charges
    at.button[0].click().run()
    assert not at.exception
    assert any("zero tenure" in w.value for w in at.warning)
    assert [m.label for m in at.metric] == ["Churn probability", "Decision threshold"]


# ---------------- Integration (real SQL Server) ----------------

def _sql_server_available():
    try:
        from src.database import create_database_engine
        engine = create_database_engine()
        with engine.connect() as c:
            c.exec_driver_sql("SELECT 1 FROM dbo.TelcoChurn WHERE 1 = 0")
        engine.dispose()
        return True
    except Exception:
        return False


sql_server = pytest.mark.skipif(not _sql_server_available(),
                                reason="SQL Server with CustomerChurnDB not reachable")


@pytest.mark.integration
@sql_server
def test_dashboard_queries_against_sql_server():
    data = src.dashboard_data.get_dashboard_data()
    assert int(data["overview"]["total_customers"]) == 7043
    assert data["contract"]["total_customers"].sum() == 7043
    assert data["tenure"]["total_customers"].sum() == 7043
    assert list(data["tenure"]["tenure_group"]) == [
        "0-6 months", "7-12 months", "13-24 months", "25-48 months", "49-72 months"]


@pytest.mark.integration
@sql_server
def test_training_data_from_sql_server_is_valid():
    from src.read_from_sql import read_customer_data
    from src.validation import validate_customer_input
    from src.train_model import FEATURE_COLUMNS
    df = read_customer_data()
    assert len(df) == 7043
    assert round((df.Churn == "Yes").mean() * 100, 2) == 26.54
    # Every real customer must pass validation without errors.
    errors = [validate_customer_input(df.iloc[[i]][FEATURE_COLUMNS], FEATURE_COLUMNS)[0]
              for i in range(len(df))]
    assert not any(errors)
