import pandas as pd

from sqlalchemy import text

from src.database import create_database_engine


def get_dashboard_data():
    """
    Retrieve business analytics directly from SQL Server.
    """

    engine = create_database_engine()

    overview_query = """
        SELECT
            COUNT(*) AS total_customers,

            SUM(
                CASE
                    WHEN Churn = 'Yes' THEN 1
                    ELSE 0
                END
            ) AS churned_customers,

            CAST(
                100.0 * SUM(
                    CASE
                        WHEN Churn = 'Yes' THEN 1
                        ELSE 0
                    END
                ) / NULLIF(COUNT(*), 0)
                AS DECIMAL(5, 2)
            ) AS churn_rate_pct,

            CAST(
                AVG(MonthlyCharges)
                AS DECIMAL(10, 2)
            ) AS avg_monthly_charges

        FROM dbo.TelcoChurn;
    """

    contract_query = """
        SELECT
            Contract,

            COUNT(*) AS total_customers,

            SUM(
                CASE
                    WHEN Churn = 'Yes' THEN 1
                    ELSE 0
                END
            ) AS churned_customers,

            CAST(
                100.0 * SUM(
                    CASE
                        WHEN Churn = 'Yes' THEN 1
                        ELSE 0
                    END
                ) / COUNT(*)
                AS DECIMAL(5, 2)
            ) AS churn_rate_pct

        FROM dbo.TelcoChurn

        GROUP BY Contract

        ORDER BY churn_rate_pct DESC;
    """

    tenure_query = """
        WITH TenureGroups AS
        (
            SELECT
                CASE
                    WHEN tenure BETWEEN 0 AND 6
                        THEN '0-6 months'

                    WHEN tenure BETWEEN 7 AND 12
                        THEN '7-12 months'

                    WHEN tenure BETWEEN 13 AND 24
                        THEN '13-24 months'

                    WHEN tenure BETWEEN 25 AND 48
                        THEN '25-48 months'

                    WHEN tenure BETWEEN 49 AND 72
                        THEN '49-72 months'
                END AS tenure_group,

                tenure,
                Churn

            FROM dbo.TelcoChurn
        )

        SELECT
            tenure_group,

            COUNT(*) AS total_customers,

            SUM(
                CASE
                    WHEN Churn = 'Yes' THEN 1
                    ELSE 0
                END
            ) AS churned_customers,

            CAST(
                100.0 * SUM(
                    CASE
                        WHEN Churn = 'Yes' THEN 1
                        ELSE 0
                    END
                ) / COUNT(*)
                AS DECIMAL(5, 2)
            ) AS churn_rate_pct

        FROM TenureGroups

        GROUP BY tenure_group

        ORDER BY MIN(tenure);
    """

    payment_query = """
        SELECT
            PaymentMethod,

            COUNT(*) AS total_customers,

            SUM(
                CASE
                    WHEN Churn = 'Yes' THEN 1
                    ELSE 0
                END
            ) AS churned_customers,

            CAST(
                100.0 * SUM(
                    CASE
                        WHEN Churn = 'Yes' THEN 1
                        ELSE 0
                    END
                ) / COUNT(*)
                AS DECIMAL(5, 2)
            ) AS churn_rate_pct

        FROM dbo.TelcoChurn

        GROUP BY PaymentMethod

        ORDER BY churn_rate_pct DESC;
    """

    try:

        with engine.connect() as connection:

            overview = pd.read_sql_query(
                text(overview_query),
                connection
            ).iloc[0].to_dict()

            contract_data = pd.read_sql_query(
                text(contract_query),
                connection
            )

            tenure_data = pd.read_sql_query(
                text(tenure_query),
                connection
            )
            # Ensure chronological tenure order

            tenure_order = [
                "0-6 months",
                "7-12 months",
                "13-24 months",
                "25-48 months",
                "49-72 months"
            ]

            tenure_data["tenure_group"] = pd.Categorical(
                tenure_data["tenure_group"],
                categories=tenure_order,
                ordered=True
            )

            tenure_data = tenure_data.sort_values(
                "tenure_group"
            ).reset_index(drop=True)

            payment_data = pd.read_sql_query(
                text(payment_query),
                connection
            )

        return {
            "overview": overview,
            "contract": contract_data,
            "tenure": tenure_data,
            "payment": payment_data
        }

    finally:
        engine.dispose()


if __name__ == "__main__":

    dashboard_data = get_dashboard_data()

    print("\n--- OVERVIEW ---")
    print(dashboard_data["overview"])

    print("\n--- CHURN BY CONTRACT ---")
    print(dashboard_data["contract"])

    print("\n--- CHURN BY TENURE ---")
    print(dashboard_data["tenure"])

    print("\n--- CHURN BY PAYMENT METHOD ---")
    print(dashboard_data["payment"])