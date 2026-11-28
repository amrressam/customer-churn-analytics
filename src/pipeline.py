from src.extract import extract_data
from src.transform import transform_data
from src.load import load_data


def run_pipeline():
    """
    Run the complete ETL pipeline:
    Extract -> Transform -> Load.
    """

    print("=" * 50)
    print("CUSTOMER CHURN ETL PIPELINE")
    print("=" * 50)

    # Step 1: Extract
    print("\nSTEP 1: EXTRACT")

    raw_data = extract_data()

    # Step 2: Transform
    print("\nSTEP 2: TRANSFORM")

    clean_data = transform_data(raw_data)

    # Step 3: Load
    print("\nSTEP 3: LOAD")

    load_data(clean_data)

    # Pipeline completed
    print("\n" + "=" * 50)
    print("ETL PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 50)


if __name__ == "__main__":
    run_pipeline()