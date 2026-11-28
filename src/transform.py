import pandas as pd

from src.extract import extract_data


def transform_data(df):
    """
    Clean customer churn data and validate data quality.
    """

    # Keep the original dataset unchanged
    df_clean = df.copy()

    print("\n--- Starting Data Transformation ---")

    original_rows = len(df_clean)

    # 1. Check for duplicate customer IDs
    duplicate_ids = df_clean["customerID"].duplicated().sum()

    if duplicate_ids > 0:
        raise ValueError(
            f"Found {duplicate_ids} duplicate customer IDs."
        )

    print("Duplicate customer IDs:", duplicate_ids)

    # 2. Inspect and clean TotalCharges
    total_charges_text = (
        df_clean["TotalCharges"]
        .astype("string")
        .str.strip()
    )

    # Identify empty values
    blank_mask = (
        total_charges_text.isna()
        | total_charges_text.eq("")
    )

    # Convert values to numeric
    numeric_charges = pd.to_numeric(
        total_charges_text,
        errors="coerce"
    )

    # Detect non-empty values that cannot be converted
    invalid_nonblank_mask = (
        ~blank_mask & numeric_charges.isna()
    )

    if invalid_nonblank_mask.any():
        raise ValueError(
            "Found non-empty TotalCharges values "
            "that cannot be converted to numbers."
        )

    print("Blank TotalCharges values:", int(blank_mask.sum()))

    # 3. Handle blank TotalCharges safely
    if blank_mask.any():

        invalid_tenure_mask = (
            blank_mask & (df_clean["tenure"] != 0)
        )

        if invalid_tenure_mask.any():
            raise ValueError(
                "Some customers have blank TotalCharges "
                "but tenure is not zero. Investigate these records."
            )

        # All blank values must belong to customers with tenure = 0
        numeric_charges.loc[blank_mask] = 0.0

        print(
            "Cleaning decision: Replaced blank TotalCharges "
            "with 0 for customers whose tenure is 0."
        )

    df_clean["TotalCharges"] = numeric_charges.astype(float)

    # 4. Validate important business rules
    if not df_clean["Churn"].isin(["Yes", "No"]).all():
        raise ValueError(
            "Unexpected values found in the Churn column."
        )

    if (df_clean["tenure"] < 0).any():
        raise ValueError("Negative tenure values were found.")

    if (df_clean["MonthlyCharges"] < 0).any():
        raise ValueError(
            "Negative MonthlyCharges values were found."
        )

    if (df_clean["TotalCharges"] < 0).any():
        raise ValueError(
            "Negative TotalCharges values were found."
        )

    # 5. Check for missing values after cleaning
    missing_values = df_clean.isna().sum()
    total_missing = int(missing_values.sum())

    if total_missing > 0:
        print("\nColumns with missing values:")
        print(missing_values[missing_values > 0])

        raise ValueError(
            "Missing values remain after transformation."
        )

    # 6. Print a summary
    print("\n--- Transformation Summary ---")
    print("Original rows:", original_rows)
    print("Rows after cleaning:", len(df_clean))
    print("Columns:", len(df_clean.columns))
    print("Missing values:", total_missing)
    print(
        "TotalCharges data type:",
        df_clean["TotalCharges"].dtype
    )

    print("\nData transformation completed successfully.")

    return df_clean


if __name__ == "__main__":

    # Extract the raw data
    df = extract_data()

    # Transform and validate the data
    df_clean = transform_data(df)