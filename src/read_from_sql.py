import pandas as pd

from sqlalchemy import text
from src.database import create_database_engine


def read_customer_data():
    """
    Read cleaned customer data from SQL Server.
    """

    engine = create_database_engine()

    query = """
        SELECT
            customerID,
            gender,
            CAST(SeniorCitizen AS INT) AS SeniorCitizen,
            Partner,
            Dependents,
            tenure,
            PhoneService,
            MultipleLines,
            InternetService,
            OnlineSecurity,
            OnlineBackup,
            DeviceProtection,
            TechSupport,
            StreamingTV,
            StreamingMovies,
            Contract,
            PaperlessBilling,
            PaymentMethod,
            CAST(MonthlyCharges AS FLOAT) AS MonthlyCharges,
            CAST(TotalCharges AS FLOAT) AS TotalCharges,
            Churn

        FROM dbo.TelcoChurn
        ORDER BY customerID;
    """

    try:

        with engine.connect() as connection:

            df = pd.read_sql_query(
                text(query),
                connection
            )

    finally:
        engine.dispose()

    # Validate the retrieved data

    if df.empty:
        raise ValueError(
            "No customer data found in SQL Server."
        )

    if df["customerID"].duplicated().any():
        raise ValueError(
            "Duplicate customer IDs found in SQL Server."
        )

    if df.isna().any().any():
        raise ValueError(
            "Missing values found in SQL Server data."
        )

    if not df["Churn"].isin(["Yes", "No"]).all():
        raise ValueError(
            "Invalid values found in Churn column."
        )

    # Ensure correct numerical data types

    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)

    df["tenure"] = df["tenure"].astype(int)

    df["MonthlyCharges"] = pd.to_numeric(
        df["MonthlyCharges"]
    )

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"]
    )

    print("\n--- SQL Data Extraction ---")

    print("Source: SQL Server, table dbo.TelcoChurn")

    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    print("\nMissing values:", df.isna().sum().sum())

    print("\nData types:")
    print(
        df[
            [
                "tenure",
                "SeniorCitizen",
                "MonthlyCharges",
                "TotalCharges",
            ]
        ].dtypes
    )

    print("\nSQL data extraction completed successfully.")

    return df


if __name__ == "__main__":

    df = read_customer_data()

    print("\n--- Sample Records ---")

    print(df.head())