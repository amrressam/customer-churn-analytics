import pandas as pd
from pathlib import Path


# Locate the project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Path to the raw dataset
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "Telco-Customer-Churn.csv"
)


def extract_data():
    """
    Read the raw customer churn dataset.
    """

    # Check whether the dataset exists
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    # Load the dataset
    df = pd.read_csv(DATA_PATH)

    # Validate that the dataset is not empty
    if df.empty:
        raise ValueError(
            "The dataset is empty."
        )

    print("Data extraction completed successfully.")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    return df


if __name__ == "__main__":
    df = extract_data()