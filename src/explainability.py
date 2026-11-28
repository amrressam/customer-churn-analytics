"""SHAP explanations for individual churn predictions.

The explanation uses the same fitted pipeline the app predicts with:
the customer is transformed by the pipeline's own preprocessor and explained
with shap.LinearExplainer on the pipeline's own Logistic Regression.

Contributions are in log-odds (the scale the model is linear in). For a linear
model they are exact: base value + sum of contributions = the model's log-odds
for this customer, i.e. sigmoid(base + sum) = predicted churn probability.
One-hot columns are summed back to the original customer field, so e.g. all
"Contract_*" columns become a single "Contract" contribution.
"""
import numpy as np
import pandas as pd
import shap
from scipy import sparse

FEATURE_LABELS = {
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "Partner": "Has partner",
    "Dependents": "Has dependents",
    "tenure": "Tenure (months)",
    "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines",
    "InternetService": "Internet service",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "Contract": "Contract type",
    "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
    "MonthlyCharges": "Monthly charges ($)",
    "TotalCharges": "Total charges ($)",
}


def _dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _column_to_feature_map(preprocessor):
    """Original feature name for every column produced by the preprocessor."""
    n_columns = sum(s.stop - s.start for s in preprocessor.output_indices_.values())
    mapping = [None] * n_columns
    for name, transformer, columns in preprocessor.transformers_:
        if name == "remainder" or transformer == "drop":
            continue
        out = preprocessor.output_indices_[name]
        if hasattr(transformer, "categories_"):        # OneHotEncoder
            sizes = [len(c) for c in transformer.categories_]
            features = np.repeat(columns, sizes)
        else:                                          # scaler / passthrough
            features = columns
        mapping[out.start:out.stop] = list(features)
    if None in mapping:
        raise ValueError("Could not map every model column to an original feature.")
    return mapping


class ChurnExplainer:
    """Explains predictions of the pipeline stored in the model artifact."""

    def __init__(self, artifact):
        model = artifact["model"]
        self.model = model
        self.feature_columns = list(artifact["feature_columns"])
        self.preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]
        if not hasattr(classifier, "coef_"):
            raise TypeError("ChurnExplainer supports linear classifiers only.")

        background = _dense(self.preprocessor.transform(
            artifact["background_data"][self.feature_columns]))
        masker = shap.maskers.Independent(background, max_samples=len(background))
        self.explainer = shap.LinearExplainer(classifier, masker)
        self.base_value = float(np.ravel(self.explainer.expected_value)[0])
        self.column_features = _column_to_feature_map(self.preprocessor)

    def explain(self, input_df):
        """Explain one customer. Returns a dict with the base value, the model's
        probability and a per-feature DataFrame sorted by absolute impact."""
        if len(input_df) != 1:
            raise ValueError("Explain exactly one customer at a time.")
        input_df = input_df[self.feature_columns]

        transformed = _dense(self.preprocessor.transform(input_df))
        column_values = np.asarray(self.explainer.shap_values(transformed)).reshape(-1)

        contributions = (
            pd.Series(column_values, index=self.column_features)
            .groupby(level=0).sum()
            .reindex(self.feature_columns)
        )

        row = input_df.iloc[0]
        table = pd.DataFrame({
            "feature": self.feature_columns,
            "label": [FEATURE_LABELS.get(f, f) for f in self.feature_columns],
            "value": [_display_value(f, row[f]) for f in self.feature_columns],
            "contribution": contributions.to_numpy(),
        })
        table["direction"] = np.where(
            table["contribution"] >= 0, "Increases churn risk", "Decreases churn risk")
        table = (table.reindex(table["contribution"].abs().sort_values(ascending=False).index)
                 .reset_index(drop=True))

        log_odds = self.base_value + float(contributions.sum())
        return {
            "base_value": self.base_value,
            "base_probability": float(_sigmoid(self.base_value)),
            "log_odds": log_odds,
            "probability": float(_sigmoid(log_odds)),
            "contributions": table,
        }


def _display_value(feature, value):
    if feature == "SeniorCitizen":
        return "Yes" if int(value) == 1 else "No"
    if feature in ("MonthlyCharges", "TotalCharges"):
        return f"${float(value):,.2f}"
    return str(value)
