
import pandas as pd


def clean_data(df):
    """
    Clean the customer churn dataset.
    """

    # Create a copy to preserve the original dataset
    df = df.copy()

    # Remove duplicate records
    df = df.drop_duplicates()

    # Remove unnecessary spaces from column names
    df.columns = df.columns.str.strip()

    # Convert TotalCharges into numeric values
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Handle missing TotalCharges values using median
    df["TotalCharges"] = df["TotalCharges"].fillna(
        df["TotalCharges"].median()
    )

    return df
