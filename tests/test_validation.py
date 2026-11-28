import pandas as pd
import pytest

from src.validation import validate_customer_input


def run(customer, feature_columns, **changes):
    row = {**customer, **changes}
    return validate_customer_input(pd.DataFrame([row]), feature_columns)


def test_valid_customer_has_no_errors_or_warnings(valid_customer, feature_columns):
    assert run(valid_customer, feature_columns) == ([], [])


def test_missing_and_unexpected_columns(valid_customer, feature_columns):
    row = {k: v for k, v in valid_customer.items() if k != "tenure"}
    row["customerID"] = "X"
    errors, _ = validate_customer_input(pd.DataFrame([row]), feature_columns)
    assert any("Missing features: tenure" in e for e in errors)
    assert any("Unexpected features: customerID" in e for e in errors)


def test_more_than_one_row_is_rejected(valid_customer, feature_columns):
    df = pd.DataFrame([valid_customer, valid_customer])
    errors, _ = validate_customer_input(df, feature_columns)
    assert "exactly one customer" in errors[0]


@pytest.mark.parametrize("tenure", [73, -1, 12.5])
def test_tenure_out_of_range_or_fractional(valid_customer, feature_columns, tenure):
    errors, _ = run(valid_customer, feature_columns, tenure=tenure)
    assert any("Tenure" in e for e in errors)


@pytest.mark.parametrize("tenure", [0, 72])
def test_tenure_boundaries_are_allowed(valid_customer, feature_columns, tenure):
    errors, _ = run(valid_customer, feature_columns, tenure=tenure,
                    TotalCharges=tenure * 70.0)
    assert errors == []


@pytest.mark.parametrize("field,value", [
    ("MonthlyCharges", "abc"),
    ("TotalCharges", "not a number"),
    ("MonthlyCharges", float("inf")),
])
def test_invalid_numeric_values(valid_customer, feature_columns, field, value):
    errors, _ = run(valid_customer, feature_columns, **{field: value})
    assert any("Numeric fields" in e for e in errors)


def test_empty_field_is_rejected(valid_customer, feature_columns):
    errors, _ = run(valid_customer, feature_columns, MonthlyCharges=None)
    assert errors == ["Some customer fields are empty."]


@pytest.mark.parametrize("changes,fragment", [
    ({"SeniorCitizen": 2}, "SeniorCitizen"),
    ({"MonthlyCharges": 0.0}, "Monthly Charges"),
    ({"MonthlyCharges": 250.0}, "Monthly Charges"),
    ({"TotalCharges": -5.0}, "Total Charges"),
])
def test_numeric_business_limits(valid_customer, feature_columns, changes, fragment):
    errors, _ = run(valid_customer, feature_columns, **changes)
    assert any(fragment in e for e in errors)


@pytest.mark.parametrize("field,value", [
    ("gender", "Unknown"),
    ("Contract", "Three year"),
    ("PaymentMethod", "Cash"),
    ("InternetService", "Cable"),
])
def test_invalid_categorical_values(valid_customer, feature_columns, field, value):
    errors, _ = run(valid_customer, feature_columns, **{field: value})
    assert errors == [f"Invalid value for {field}: {value}"]


def test_no_phone_service_requires_matching_multiple_lines(valid_customer, feature_columns):
    errors, _ = run(valid_customer, feature_columns, PhoneService="No", MultipleLines="Yes")
    assert any("must be 'No phone service'" in e for e in errors)


def test_phone_service_cannot_have_no_phone_service_lines(valid_customer, feature_columns):
    errors, _ = run(valid_customer, feature_columns,
                    PhoneService="Yes", MultipleLines="No phone service")
    assert any("cannot be 'No phone service'" in e for e in errors)


def test_no_internet_requires_no_internet_addons(valid_customer, feature_columns):
    errors, _ = run(valid_customer, feature_columns, InternetService="No")
    assert len(errors) == 6
    assert all("must be 'No internet service'" in e for e in errors)


def test_internet_customer_cannot_have_no_internet_addon(valid_customer, feature_columns):
    errors, _ = run(valid_customer, feature_columns, TechSupport="No internet service")
    assert errors == ["TechSupport cannot be 'No internet service' when InternetService is DSL."]


def test_customer_without_internet_is_valid(valid_customer, feature_columns):
    addons = {k: "No internet service" for k in [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"]}
    errors, _ = run(valid_customer, feature_columns, InternetService="No",
                    MonthlyCharges=20.0, TotalCharges=240.0, **addons)
    assert errors == []


@pytest.mark.parametrize("changes,fragment", [
    ({"tenure": 1, "MonthlyCharges": 30.0, "TotalCharges": 20000.0}, "unusual"),
    ({"tenure": 24, "TotalCharges": 100.0}, "unusual"),
    ({"tenure": 0, "TotalCharges": 500.0}, "zero tenure"),
    ({"TotalCharges": 0.0}, "Total Charges is zero"),
    ({"MonthlyCharges": 150.0, "TotalCharges": 1800.0}, "outside the range"),
])
def test_suspicious_values_warn_but_do_not_block(valid_customer, feature_columns,
                                                 changes, fragment):
    errors, warnings = run(valid_customer, feature_columns, **changes)
    assert errors == []
    assert any(fragment in w for w in warnings)


def test_streamlit_form_limits_match_validator():
    """app.py builds its number inputs from these constants; check they are sane."""
    from src.validation import (MONTHLY_CHARGES_RANGE, TENURE_RANGE,
                                TOTAL_CHARGES_RANGE, TRAINING_MONTHLY_RANGE)
    assert TENURE_RANGE == (0, 72)
    assert MONTHLY_CHARGES_RANGE[0] > 0
    assert MONTHLY_CHARGES_RANGE[0] <= TRAINING_MONTHLY_RANGE[0]
    assert TRAINING_MONTHLY_RANGE[1] <= MONTHLY_CHARGES_RANGE[1]
    assert TOTAL_CHARGES_RANGE[0] == 0
    app_source = (__import__("pathlib").Path(__file__).parents[1] / "app.py").read_text("utf-8")
    for name in ("TENURE_RANGE", "MONTHLY_CHARGES_RANGE", "TOTAL_CHARGES_RANGE"):
        assert f"*{name}" in app_source, f"app.py form should use {name}"
