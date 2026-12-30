import pandas as pd

from src.data.prepare_data import (
    clean_heart_disease_data
)


def sample_source_data():

    return pd.DataFrame({

        "id": [1, 2, 3, 4],

        "age": [55, 60, 48, 52],

        "sex": [
            "Male",
            "Female",
            "Male",
            "Female"
        ],

        "trestbps": [
            130,
            0,
            120,
            125
        ],

        "chol": [
            250,
            220,
            -1,
            190
        ],

        "num": [
            0,
            2,
            1,
            None
        ],

        "dataset": [
            "Cleveland",
            "Cleveland",
            "Cleveland",
            "Cleveland"
        ]

    })


def test_binary_target_is_created():

    df = sample_source_data()

    cleaned = clean_heart_disease_data(df)

    assert cleaned["target"].tolist() == [
        0,
        1,
        1
    ]


def test_original_target_is_removed():

    df = sample_source_data()

    cleaned = clean_heart_disease_data(df)

    assert "num" not in cleaned.columns

    assert "target" in cleaned.columns


def test_identifiers_are_removed():

    df = sample_source_data()

    cleaned = clean_heart_disease_data(df)

    assert "id" not in cleaned.columns

    assert "dataset" not in cleaned.columns


def test_invalid_measurements_become_missing():

    df = sample_source_data()

    cleaned = clean_heart_disease_data(df)

    assert pd.isna(
        cleaned.loc[1, "trestbps"]
    )

    assert pd.isna(
        cleaned.loc[2, "chol"]
    )


def test_duplicate_rows_are_removed():

    df = sample_source_data()

    duplicated_df = pd.concat(
        [
            df,
            df.iloc[[0]]
        ],
        ignore_index=True
    )

    cleaned = clean_heart_disease_data(
        duplicated_df
    )

    assert len(cleaned) == 3