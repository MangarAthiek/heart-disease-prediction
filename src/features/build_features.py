
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder


# Explicitly identify categorical variables.
# These are numeric-coded categories in the UCI heart disease dataset.
CATEGORICAL_FEATURES = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "thal"
]


def get_feature_groups(X):
    """
    Identify numerical and categorical features.

    Parameters
    ----------
    X : pandas.DataFrame
        Predictor variables.

    Returns
    -------
    numerical_features : list
        Numerical predictor names.
    categorical_features : list
        Categorical predictor names.
    """

    categorical_features = [
        column for column in X.columns
        if column in CATEGORICAL_FEATURES
        or str(X[column].dtype) in ["object", "category", "bool", "string"]
    ]

    numerical_features = [
        column for column in X.columns
        if column not in categorical_features
    ]

    return numerical_features, categorical_features


def build_preprocessor(X):
    """
    Build preprocessing pipeline for numerical and categorical features.
    """

    numerical_features, categorical_features = get_feature_groups(X)

    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features)
        ],
        remainder="drop"
    )

    return preprocessor


def prepare_features(df):
    """
    Separate predictors (X) and target (y).
    """

    if "target" not in df.columns:
        raise ValueError("The dataset must contain a 'target' column.")

    X = df.drop(columns=["target"]).copy()
    y = df["target"].copy()

    return X, y

