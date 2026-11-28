import pandas as pd

from sqlalchemy import inspect

from src.database import create_database_engine


TABLE = "TelcoChurn"


def load_data(df_clean):
    """
    Load cleaned customer data into SQL Server.
    Avoid inserting duplicate customer records.
    """

    # 1. Validate the input data

    if df_clean.empty:
        raise ValueError("The dataset is empty.")

    if df_clean["customerID"].duplicated().any():
        raise ValueError(
            "Duplicate customer IDs detected."
        )

    if df_clean.isna().any().any():
        raise ValueError(
            "Missing values detected in the cleaned dataset."
        )

    # 2. Prepare the data for SQL Server

    upload_df = df_clean.copy()

    upload_df["SeniorCitizen"] = (
        upload_df["SeniorCitizen"].astype(int)
    )

    upload_df["TotalCharges"] = (
        pd.to_numeric(
            upload_df["TotalCharges"],
            errors="raise",
        ).astype(float)
    )

    expected_ids = set(
        upload_df["customerID"].astype(str)
    )

    engine = create_database_engine()

    try:

        # 3. Check the existing SQL Server data

        if not inspect(engine).has_table(TABLE, schema="dbo"):
            raise RuntimeError(
                f"Table dbo.{TABLE} does not exist. "
                "Create it first by running sql/create_database.sql."
            )

        with engine.begin() as connection:

            existing_ids = set(
                connection.exec_driver_sql(
                    "SELECT customerID FROM dbo.TelcoChurn"
                ).scalars().all()
            )

            if not existing_ids:

                # The table is empty: insert the cleaned data

                upload_df.to_sql(
                    name=TABLE,
                    schema="dbo",
                    con=connection,
                    if_exists="append",
                    index=False,
                    chunksize=1000,
                )

                print(
                    f"Successfully loaded {len(upload_df)} rows."
                )

            elif existing_ids == expected_ids:

                # The same customer IDs are already present

                print(
                    "The source customer IDs already exist "
                    "in SQL Server."
                )

                print(
                    "Skipping insertion to avoid duplicate records."
                )

            else:

                # Never mix an unexpected dataset with existing data

                raise RuntimeError(
                    "The customer IDs in SQL Server do not match "
                    "the source dataset. Inspect the table before "
                    "loading any additional records."
                )

        # 4. Verify the final row count

        with engine.connect() as connection:

            database_count = connection.exec_driver_sql(
                "SELECT COUNT(*) FROM dbo.TelcoChurn"
            ).scalar_one()

            print("\n--- Load Verification ---")
            print("Rows in source:", len(upload_df))
            print("Rows in SQL Server:", database_count)

            if database_count != len(upload_df):
                raise RuntimeError(
                    "Row count validation failed."
                )

            print("Load verification completed successfully.")

    finally:
        engine.dispose()


if __name__ == "__main__":

    from src.extract import extract_data
    from src.transform import transform_data

    raw_data = extract_data()

    clean_data = transform_data(raw_data)

    load_data(clean_data)