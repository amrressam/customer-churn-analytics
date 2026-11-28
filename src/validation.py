"""Validation of a single customer record before prediction.

Errors block the prediction. Warnings are shown to the user, but the
prediction still runs.

The range constants are also used by the Streamlit form in app.py, so the
input controls and the validator always agree.
"""
import math

TENURE_RANGE = (0, 72)                 # months; the dataset maximum is 72
MONTHLY_CHARGES_RANGE = (1.0, 200.0)   # hard limits accepted by the form
TOTAL_CHARGES_RANGE = (0.0, 20000.0)
# Range seen in the training data; outside it the model is extrapolating.
TRAINING_MONTHLY_RANGE = (18.25, 118.75)
# In the training data TotalCharges / (tenure * MonthlyCharges) lies between
# 0.69 and 1.57 (median 1.00); only 2 of 7,032 customers fall outside 0.5-1.5.
TOTAL_CHARGES_RATIO_RANGE = (0.5, 1.5)

YES_NO = ["Yes", "No"]
INTERNET_ADDONS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
ALLOWED_VALUES = {
    "gender": ["Female", "Male"],
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    **{addon: ["Yes", "No", "No internet service"] for addon in INTERNET_ADDONS},
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ],
}
NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def _check_structure(input_df, feature_columns):
    errors = []
    missing = set(feature_columns) - set(input_df.columns)
    extra = set(input_df.columns) - set(feature_columns)
    if missing:
        errors.append(f"Missing features: {', '.join(sorted(missing))}")
    if extra:
        errors.append(f"Unexpected features: {', '.join(sorted(extra))}")
    if len(input_df) != 1:
        errors.append("Please provide exactly one customer record.")
    return errors


def _check_numeric(row):
    errors, warnings = [], []
    try:
        values = {col: float(row[col]) for col in NUMERIC_COLUMNS}
    except (ValueError, TypeError):
        return ["Numeric fields contain invalid values."], warnings
    if not all(math.isfinite(v) for v in values.values()):
        return ["Numeric fields must contain finite numbers."], warnings

    senior, tenure = values["SeniorCitizen"], values["tenure"]
    monthly, total = values["MonthlyCharges"], values["TotalCharges"]

    if senior not in (0, 1):
        errors.append("SeniorCitizen must be 0 or 1.")
    if not (TENURE_RANGE[0] <= tenure <= TENURE_RANGE[1]) or not tenure.is_integer():
        errors.append(
            f"Tenure must be a whole number between {TENURE_RANGE[0]} and {TENURE_RANGE[1]}.")
    if not MONTHLY_CHARGES_RANGE[0] <= monthly <= MONTHLY_CHARGES_RANGE[1]:
        errors.append(
            f"Monthly Charges must be between ${MONTHLY_CHARGES_RANGE[0]:,.0f} "
            f"and ${MONTHLY_CHARGES_RANGE[1]:,.0f}.")
    if not TOTAL_CHARGES_RANGE[0] <= total <= TOTAL_CHARGES_RANGE[1]:
        errors.append(
            f"Total Charges must be between ${TOTAL_CHARGES_RANGE[0]:,.0f} "
            f"and ${TOTAL_CHARGES_RANGE[1]:,.0f}.")
    if errors:
        return errors, warnings

    # Business-consistency warnings (prediction still allowed).
    if not TRAINING_MONTHLY_RANGE[0] <= monthly <= TRAINING_MONTHLY_RANGE[1]:
        warnings.append(
            f"Monthly Charges of ${monthly:,.2f} is outside the range seen in the "
            f"training data (${TRAINING_MONTHLY_RANGE[0]}-${TRAINING_MONTHLY_RANGE[1]}); "
            "the prediction may be less reliable.")
    if tenure == 0 and total != 0:
        warnings.append(
            "Customers with zero tenure have zero Total Charges in the dataset. "
            "Please verify this value.")
    elif tenure > 0 and total == 0:
        warnings.append("Total Charges is zero despite the customer having an active tenure.")
    elif tenure > 0:
        expected = tenure * monthly
        low, high = TOTAL_CHARGES_RATIO_RANGE
        if not low * expected <= total <= high * expected:
            warnings.append(
                f"Total Charges (${total:,.2f}) is unusual for {int(tenure)} "
                f"month{'s' if tenure != 1 else ''} at "
                f"${monthly:,.2f}/month (expected about ${expected:,.2f}). "
                "Please verify this value.")
    return errors, warnings


def _check_categorical(row):
    errors = [f"Invalid value for {col}: {row[col]}"
              for col, allowed in ALLOWED_VALUES.items() if row[col] not in allowed]
    if errors:
        return errors

    # Service dependencies, checked in both directions.
    if row["PhoneService"] == "No" and row["MultipleLines"] != "No phone service":
        errors.append("MultipleLines must be 'No phone service' when PhoneService is No.")
    if row["PhoneService"] == "Yes" and row["MultipleLines"] == "No phone service":
        errors.append("MultipleLines cannot be 'No phone service' when PhoneService is Yes.")

    for addon in INTERNET_ADDONS:
        if row["InternetService"] == "No" and row[addon] != "No internet service":
            errors.append(f"{addon} must be 'No internet service' when InternetService is No.")
        if row["InternetService"] != "No" and row[addon] == "No internet service":
            errors.append(
                f"{addon} cannot be 'No internet service' "
                f"when InternetService is {row['InternetService']}.")
    return errors


def validate_customer_input(input_df, feature_columns):
    """Return (errors, warnings) for a one-row customer DataFrame."""
    errors = _check_structure(input_df, feature_columns)
    if errors:
        return errors, []

    if input_df.isnull().any().any():
        return ["Some customer fields are empty."], []

    row = input_df.iloc[0]
    errors, warnings = _check_numeric(row)
    errors += _check_categorical(row)
    return errors, warnings
