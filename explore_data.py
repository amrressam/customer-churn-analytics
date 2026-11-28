"""Initial exploration of the raw Telco dataset (development/documentation only).

Findings here drove the cleaning rules in src/transform.py, e.g. the 11 blank
TotalCharges values that all belong to customers with tenure = 0.

Run with:  python explore_data.py
"""
from pathlib import Path

import pandas as pd

# Load the dataset

file_path = Path(__file__).resolve().parent / "data" / "Telco-Customer-Churn.csv"

df = pd.read_csv(file_path)

print('-first 5 rows:')
print(df.head())

print('-dataset shape:')
print(df.shape)

print('-column names:')
print(df.columns.tolist())

print('-dataset information:')
df.info()

print('-missing values:')
print(df.isna().sum())

print('-duplicated rows:')
print(df.duplicated().sum())

# Which contract types have the highest customer churn rate?

contract_summary = df.groupby("Contract").agg(

    total_customers=("Churn","size"),
    churned_customers=(
        "Churn",
        lambda x: (x == "Yes").sum()
    )
)

contract_summary["churn_rate_pct"] = (
    contract_summary["churned_customers"]
    / contract_summary["total_customers"]
    * 100
).round(2)

contract_summary = contract_summary.sort_values(
    by="churn_rate_pct",
    ascending=False
)

print("\n--- Churn Analysis by Contract Type ---")
print(contract_summary)


# Check TotalCharges data quality

# Data Cleaning: TotalCharges

df_clean = df.copy()

# Convert TotalCharges to numeric
df_clean["TotalCharges"] = pd.to_numeric(
    df_clean["TotalCharges"]
    .astype("string")
    .str.strip()
    .replace("", pd.NA),
    errors="coerce"
)

# Identify invalid values
invalid_mask = df_clean["TotalCharges"].isna()

print("\n--- Data Quality Check ---")

print(
    "Invalid TotalCharges values:",
    invalid_mask.sum()
)

print("\n--- Tenure of Customers with Invalid TotalCharges ---")

print(
    df_clean.loc[invalid_mask, "tenure"]
    .value_counts(dropna=False)
)

# Handle invalid values only if all have tenure = 0
if invalid_mask.any():

    if (df_clean.loc[invalid_mask, "tenure"] == 0).all():

        df_clean.loc[invalid_mask, "TotalCharges"] = 0.0

        print(
            "\nCleaning decision: Set TotalCharges to 0 "
            "for customers with tenure = 0."
        )

    else:
        print(
            "\nWarning: Some invalid values have tenure != 0. "
            "Investigate them before proceeding."
        )

# Verify the result
print("\n--- Validation After Cleaning ---")

print("TotalCharges data type:", df_clean["TotalCharges"].dtype)

print(
    "Missing TotalCharges values:",
    df_clean["TotalCharges"].isna().sum()
)
