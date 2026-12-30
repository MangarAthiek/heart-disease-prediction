import pandas as pd

from src.features.build_features import (
    prepare_features,
    get_feature_groups,
    build_preprocessor
)


def test_prepare_features():

    df = pd.DataFrame({

        "age": [50, 60],

        "sex": [
            "Male",
            "Female"
        ],

        "cp": [
            "typical angina",
            "asymptomatic"
        ],

        "target": [0, 1]

    })

    X, y = prepare_features(df)

    assert "target" not in X.columns

    assert y.tolist() == [0, 1]


def test_numeric_categorical_features():

    X = pd.DataFrame({

        "age": [45, 60],

        "sex": [0, 1],

        "cp": [1, 3],

        "chol": [220, 250]

    })

    numerical, categorical = get_feature_groups(X)

    assert "age" in numerical

    assert "chol" in numerical

    assert "sex" in categorical

    assert "cp" in categorical


def test_preprocessor():

    X = pd.DataFrame({

        "age": [45, None, 60, 55],

        "sex": [
            "Male",
            "Female",
            "Male",
            "Female"
        ],

        "cp": [
            "typical angina",
            "asymptomatic",
            "non-anginal",
            "atypical angina"
        ]

    })

    preprocessor = build_preprocessor(X)

    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == len(X)

    assert transformed.shape[1] >= 3