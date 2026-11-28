"""ETL tests. Loading runs against a temporary SQLite database attached as the
schema "dbo", so the real `dbo.TelcoChurn` statements in src/load.py execute
unchanged without touching SQL Server."""
import pandas as pd
import pytest
from sqlalchemy import create_engine, event

import src.extract as extract
import src.load as load
from src.transform import transform_data

RAW_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]


def raw_row(customer_id, tenure=12, total="840.0", churn="No"):
    return [customer_id, "Female", 0, "Yes", "No", tenure, "Yes", "No", "DSL", "No", "Yes",
            "No", "No", "No", "No", "Month-to-month", "Yes", "Electronic check", 70.0,
            total, churn]


@pytest.fixture
def raw_df():
    # TotalCharges is text in the source CSV; new customers have a blank value.
    return pd.DataFrame([
        raw_row("0001-A"),
        raw_row("0002-B", tenure=0, total=" "),
        raw_row("0003-C", tenure=24, total="1680.5", churn="Yes"),
    ], columns=RAW_COLUMNS)


# ---------------- Extract ----------------

def test_extract_reads_csv(tmp_path, monkeypatch, raw_df):
    path = tmp_path / "telco.csv"
    raw_df.to_csv(path, index=False)
    monkeypatch.setattr(extract, "DATA_PATH", path)
    df = extract.extract_data()
    assert df.shape == (3, 21)
    assert list(df.columns) == RAW_COLUMNS


def test_extract_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(extract, "DATA_PATH", tmp_path / "nope.csv")
    with pytest.raises(FileNotFoundError):
        extract.extract_data()


def test_extract_empty_file(tmp_path, monkeypatch):
    path = tmp_path / "empty.csv"
    pd.DataFrame(columns=RAW_COLUMNS).to_csv(path, index=False)
    monkeypatch.setattr(extract, "DATA_PATH", path)
    with pytest.raises(ValueError, match="empty"):
        extract.extract_data()


# ---------------- Transform ----------------

def test_transform_converts_total_charges_and_fills_new_customers(raw_df):
    clean = transform_data(raw_df)
    assert clean["TotalCharges"].dtype == float
    assert clean.loc[clean.customerID == "0002-B", "TotalCharges"].item() == 0.0
    assert clean.loc[clean.customerID == "0003-C", "TotalCharges"].item() == 1680.5
    assert clean.isna().sum().sum() == 0
    assert len(clean) == len(raw_df)


def test_transform_does_not_modify_input(raw_df):
    before = raw_df.copy()
    transform_data(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)


def test_transform_rejects_duplicate_ids(raw_df):
    raw_df.loc[2, "customerID"] = "0001-A"
    with pytest.raises(ValueError, match="duplicate"):
        transform_data(raw_df)


def test_transform_rejects_blank_total_with_tenure(raw_df):
    raw_df.loc[0, "TotalCharges"] = ""
    with pytest.raises(ValueError, match="tenure is not zero"):
        transform_data(raw_df)


def test_transform_rejects_non_numeric_total(raw_df):
    raw_df.loc[0, "TotalCharges"] = "abc"
    with pytest.raises(ValueError, match="cannot be converted"):
        transform_data(raw_df)


def test_transform_rejects_invalid_churn(raw_df):
    raw_df.loc[0, "Churn"] = "Maybe"
    with pytest.raises(ValueError, match="Churn"):
        transform_data(raw_df)


# ---------------- Load ----------------

@pytest.fixture
def sqlite_dbo(tmp_path, monkeypatch):
    """Point load.py at a SQLite database that has a 'dbo' schema."""
    dbo_file = tmp_path / "dbo.sqlite"

    def make_engine():
        engine = create_engine(f"sqlite:///{tmp_path / 'main.sqlite'}")

        @event.listens_for(engine, "connect")
        def attach(dbapi_connection, _):
            dbapi_connection.execute(f"ATTACH DATABASE '{dbo_file}' AS dbo")

        return engine

    monkeypatch.setattr(load, "create_database_engine", make_engine)
    return make_engine


def count_rows(make_engine):
    engine = make_engine()
    try:
        with engine.connect() as c:
            return c.exec_driver_sql("SELECT COUNT(*) FROM dbo.TelcoChurn").scalar_one()
    finally:
        engine.dispose()


def create_empty_table(make_engine, clean_df):
    engine = make_engine()
    clean_df.head(0).to_sql("TelcoChurn", engine, schema="dbo", index=False)
    engine.dispose()


def test_load_inserts_into_empty_table(sqlite_dbo, raw_df):
    clean = transform_data(raw_df)
    create_empty_table(sqlite_dbo, clean)
    load.load_data(clean)
    assert count_rows(sqlite_dbo) == 3


def test_load_twice_does_not_duplicate(sqlite_dbo, raw_df, capsys):
    clean = transform_data(raw_df)
    create_empty_table(sqlite_dbo, clean)
    load.load_data(clean)
    load.load_data(clean)
    assert count_rows(sqlite_dbo) == 3
    assert "Skipping insertion" in capsys.readouterr().out


def test_load_refuses_to_mix_different_datasets(sqlite_dbo, raw_df):
    clean = transform_data(raw_df)
    create_empty_table(sqlite_dbo, clean)
    load.load_data(clean)
    other = clean.copy()
    other.loc[0, "customerID"] = "9999-Z"
    with pytest.raises(RuntimeError, match="do not match"):
        load.load_data(other)
    assert count_rows(sqlite_dbo) == 3


def test_load_requires_existing_table(sqlite_dbo, raw_df):
    with pytest.raises(RuntimeError, match="create_database.sql"):
        load.load_data(transform_data(raw_df))


def test_load_rejects_duplicate_ids_before_connecting(raw_df, monkeypatch):
    monkeypatch.setattr(load, "create_database_engine",
                        lambda: pytest.fail("should not connect"))
    clean = transform_data(raw_df)
    duplicated = pd.concat([clean, clean.iloc[[0]]])
    with pytest.raises(ValueError, match="Duplicate"):
        load.load_data(duplicated)
