"""Single source of truth for the saved model artifact.

Training (src/train_model.py) saves through `save_artifact` and the Streamlit
app loads through `load_artifact`, so both always use the same file and the
same required contents.
"""
from pathlib import Path

import joblib
import sklearn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"

REQUIRED_KEYS = {
    "model",               # fitted scikit-learn Pipeline (preprocessing + classifier)
    "model_name",          # display name, e.g. "Logistic Regression"
    "threshold",           # decision threshold applied to P(churn)
    "feature_columns",     # input columns, in the order the model expects
    "categorical_features",
    "numerical_features",
    "background_data",     # sample of training rows used as the SHAP baseline
    "metrics",             # held-out test metrics recorded at training time
    "trained_at",          # ISO timestamp of the training run
    "sklearn_version",     # version used to train; checked on load
}


def save_artifact(artifact, path=MODEL_PATH):
    missing = REQUIRED_KEYS - set(artifact)
    if missing:
        raise ValueError(f"Artifact is missing keys: {', '.join(sorted(missing))}")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    return path


def predict_churn(artifact, input_df):
    """Return (churn probability, will_churn) for a one-row DataFrame.
    A customer is classified as churn when probability >= threshold."""
    probability = float(artifact["model"].predict_proba(input_df)[0, 1])
    return probability, probability >= artifact["threshold"]


def load_artifact(path=MODEL_PATH):
    """Load and check the artifact. Returns (artifact, warnings)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path}. Train it with: python -m src.train_model"
        )

    artifact = joblib.load(path)
    if not isinstance(artifact, dict):
        raise ValueError("Model file has an unexpected format. Retrain the model.")

    missing = REQUIRED_KEYS - set(artifact)
    if missing:
        raise ValueError(
            f"Model file is outdated (missing: {', '.join(sorted(missing))}). "
            "Retrain with: python -m src.train_model"
        )

    if not 0 < artifact["threshold"] < 1:
        raise ValueError(f"Invalid decision threshold: {artifact['threshold']}")

    model_features = list(getattr(artifact["model"], "feature_names_in_", []))
    if model_features != list(artifact["feature_columns"]):
        raise ValueError("Model features do not match the stored feature columns.")

    warnings = []
    if artifact["sklearn_version"] != sklearn.__version__:
        warnings.append(
            f"Model was trained with scikit-learn {artifact['sklearn_version']} "
            f"but {sklearn.__version__} is installed. Retrain if predictions look wrong."
        )
    return artifact, warnings
