
"""
Data cleaning and preparation.

Input:
data/raw/heart_disease_uci.csv

Output:
data/processed/heart_disease_clean.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "heart_disease_uci.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DATA_PATH = (
    PROCESSED_DIR / "heart_disease_clean.csv"
)


def load_data():
    """Load the original dataset."""

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            "Raw dataset not found. Run download_data.py first."
        )

    df = pd.read_csv(RAW_DATA_PATH)

    print("\nDataset successfully loaded.")
    print(f"Shape: {df.shape}")

    return df


def inspect_data(df):
    """Display basic information about the dataset."""

    print("\nFirst five observations:")
    print(df.head())

    print("\nDataset information:")
    df.info()

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nStatistical summary:")
    print(df.describe(include="all").T)


def clean_data(df):
    """Clean the dataset and create the binary target."""

    df = df.copy()

    # Remove exact duplicate records
    df = df.drop_duplicates()

    # Remove unnecessary whitespace from column names
    df.columns = df.columns.str.strip()

    # Check required target column
    if "num" not in df.columns:
        raise ValueError(
            "Expected target column 'num' was not found."
        )

    # Remove records with missing target values
    df = df.dropna(subset=["num"])

    # Convert original outcome to numeric
    df["num"] = pd.to_numeric(
        df["num"], errors="coerce"
    )

    df = df.dropna(subset=["num"])

    # Binary classification target
    df["target"] = (df["num"] > 0).astype(int)

    # Convert numeric columns
    numeric_columns = [
        "age",
        "trestbps",
        "chol",
        "thalch",
        "oldpeak",
        "ca"
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

    # Zero values in resting blood pressure and cholesterol
    # are not physiologically valid measurements.
    for column in ["trestbps", "chol"]:
        if column in df.columns:
            df.loc[df[column] <= 0, column] = np.nan

    # Remove identifier and original target from predictors
    df = df.drop(
        columns=["id", "dataset", "num"],
        errors="ignore"
    )

    # Replace infinite values
    df = df.replace([np.inf, -np.inf], np.nan)

    return df


def save_data(df):
    """Save the cleaned dataset."""

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        PROCESSED_DATA_PATH,
        index=False
    )

    print(f"\nCleaned dataset saved to:")
    print(PROCESSED_DATA_PATH)


def prepare_data():
    """Execute the complete data preparation process."""

    df = load_data()

    inspect_data(df)

    cleaned_df = clean_data(df)

    print("\nCleaned dataset shape:")
    print(cleaned_df.shape)

    print("\nTarget distribution:")
    print(cleaned_df["target"].value_counts())

    print("\nMissing values after cleaning:")
    print(cleaned_df.isnull().sum())

    save_data(cleaned_df)

    return cleaned_df


if __name__ == "__main__":
    prepare_data()
