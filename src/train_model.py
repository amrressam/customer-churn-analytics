"""Train, evaluate and save the churn model used by the Streamlit app.

Run with:  python -m src.train_model

Methodology
-----------
1. Split the data: 60% train / 20% validation / 20% test (stratified).
2. Compare Logistic Regression and Random Forest on the validation set.
3. Compare decision thresholds for the selected model on the validation set.
4. Refit the selected model on train + validation and evaluate it once on
   the untouched test set.
5. Save one artifact (model + threshold + metadata) to models/churn_model.joblib,
   which is the file the app loads.
"""
from datetime import datetime, timezone

import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.model_artifact import MODEL_PATH, save_artifact

CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
NUMERICAL_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

SELECTED_MODEL = "Logistic Regression"
# Chosen from the validation threshold comparison: catches far more churners
# than 0.50 at an acceptable precision cost (see README).
SELECTED_THRESHOLD = 0.30
CANDIDATE_THRESHOLDS = [0.30, 0.40, 0.50, 0.60]
RANDOM_STATE = 42
SHAP_BACKGROUND_SIZE = 200


def build_models():
    """Candidate pipelines. Both take the raw 19 customer columns as input."""
    logistic = Pipeline([
        ("preprocessor", ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numerical", StandardScaler(), NUMERICAL_FEATURES),
        ])),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    forest = Pipeline([
        ("preprocessor", ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numerical", "passthrough", NUMERICAL_FEATURES),
        ])),
        ("classifier", RandomForestClassifier(
            n_estimators=300, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    return {"Logistic Regression": logistic, "Random Forest": forest}


def evaluate(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "roc_auc": roc_auc_score(y_true, probabilities),
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def print_table(title, rows):
    print(f"\n--- {title} ---")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def prepare_data(df):
    X = df[FEATURE_COLUMNS].copy()
    y = df["Churn"].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Unexpected values found in the Churn target.")
    return X, y


def train_model(df=None, model_path=MODEL_PATH):
    if df is None:
        from src.read_from_sql import read_customer_data
        df = read_customer_data()

    X, y = prepare_data(df)
    print(f"\nCustomers: {len(df)} | Features: {len(FEATURE_COLUMNS)} | "
          f"Churn rate: {y.mean():.2%}")

    # 1. Split: test set is held out until the final evaluation.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=RANDOM_STATE, stratify=y_dev)
    print(f"Train: {len(X_train)} | Validation: {len(X_val)} | Test: {len(X_test)}")

    # 2. Model comparison on validation data.
    comparison, val_probabilities = [], {}
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        val_probabilities[name] = model.predict_proba(X_val)[:, 1]
        comparison.append({"model": name, **evaluate(y_val, val_probabilities[name], 0.50)})
    print_table("Model comparison (validation, threshold 0.50)", comparison)

    # 3. Threshold comparison for the selected model on validation data.
    threshold_rows = [evaluate(y_val, val_probabilities[SELECTED_MODEL], t)
                      for t in CANDIDATE_THRESHOLDS]
    print_table(f"Threshold comparison: {SELECTED_MODEL} (validation)", threshold_rows)

    # 4. Final model: refit on train + validation, evaluate once on test.
    final_model = build_models()[SELECTED_MODEL]
    final_model.fit(X_dev, y_dev)
    test_probabilities = final_model.predict_proba(X_test)[:, 1]
    test_default = evaluate(y_test, test_probabilities, 0.50)
    test_selected = evaluate(y_test, test_probabilities, SELECTED_THRESHOLD)
    print_table("Final test evaluation", [test_default, test_selected])

    # 5. Save the single artifact the app loads.
    artifact = {
        "model": final_model,
        "model_name": SELECTED_MODEL,
        "threshold": SELECTED_THRESHOLD,
        "feature_columns": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numerical_features": NUMERICAL_FEATURES,
        "background_data": X_dev.sample(
            n=min(SHAP_BACKGROUND_SIZE, len(X_dev)), random_state=RANDOM_STATE
        ).reset_index(drop=True),
        "metrics": {
            "test_at_threshold": test_selected,
            "test_at_0.50": test_default,
            "validation_model_comparison": comparison,
            "validation_thresholds": threshold_rows,
            "n_train": len(X_train), "n_validation": len(X_val), "n_test": len(X_test),
        },
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
    }
    path = save_artifact(artifact, model_path)
    print(f"\nSaved {SELECTED_MODEL} (threshold {SELECTED_THRESHOLD}) to: {path}")
    return artifact


if __name__ == "__main__":
    train_model()
