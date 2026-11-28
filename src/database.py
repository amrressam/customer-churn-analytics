"""SQL Server connection shared by the ETL, training and dashboard code.

Configuration comes from environment variables, so no machine names or
credentials are stored in the code:

    CHURN_DB_SERVER     SQL Server instance   (default: localhost)
    CHURN_DB_NAME       database name         (default: CustomerChurnDB)
    CHURN_DB_USER       optional SQL login; if unset, Windows Authentication is used
    CHURN_DB_PASSWORD   password for CHURN_DB_USER
"""
import os
from urllib.parse import quote_plus

import pyodbc
from sqlalchemy import create_engine

SUPPORTED_DRIVERS = ["ODBC Driver 18 for SQL Server", "ODBC Driver 17 for SQL Server"]


def get_connection_string():
    server = os.getenv("CHURN_DB_SERVER", "localhost")
    database = os.getenv("CHURN_DB_NAME", "CustomerChurnDB")
    user = os.getenv("CHURN_DB_USER")
    password = os.getenv("CHURN_DB_PASSWORD")

    available = pyodbc.drivers()
    driver = next((d for d in SUPPORTED_DRIVERS if d in available), None)
    if driver is None:
        raise RuntimeError(
            "No supported SQL Server ODBC driver found. "
            "Install 'ODBC Driver 18 for SQL Server' (or 17)."
        )

    if user:
        if not password:
            raise ValueError("CHURN_DB_PASSWORD must be set when CHURN_DB_USER is set.")
        auth = f"UID={user};PWD={password};"
    else:
        auth = "Trusted_Connection=yes;"

    return (
        f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};{auth}"
        "Encrypt=yes;TrustServerCertificate=yes;"
    )


def create_database_engine():
    """Create a SQLAlchemy engine for SQL Server."""
    url = "mssql+pyodbc:///?odbc_connect=" + quote_plus(get_connection_string())
    return create_engine(url, fast_executemany=True)
