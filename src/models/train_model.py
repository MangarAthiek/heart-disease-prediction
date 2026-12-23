
"""
Train and compare multiple classification models.
"""

from pathlib import Path
import json

import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.svm import SVC

from src.features.build_features import (
    build_preprocessor,
    prepare_features
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "heart_disease_clean.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "metrics"
)

PROCESSED_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

RANDOM_STATE = 42


def load_processed_data():
    """Load cleaned dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Cleaned data not found. Run prepare_data.py."
        )

    return pd.read_csv(DATA_PATH)


def split_data(X, y):
    """Split dataset into training and testing sets."""

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )


def save_splits(X_train, X_test, y_train, y_test):
    """Save training and testing data."""

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    X_train.to_csv(
        PROCESSED_DIR / "X_train.csv",
        index=False
    )

    X_test.to_csv(
        PROCESSED_DIR / "X_test.csv",
        index=False
    )

    y_train.to_csv(
        PROCESSED_DIR / "y_train.csv",
        index=False,
        header=True
    )

    y_test.to_csv(
        PROCESSED_DIR / "y_test.csv",
        index=False,
        header=True
    )


def get_models():
    """Define classification models."""

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=7
        ),

        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "SVM": SVC(
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        )
    }


def train_models(X_train, y_train):
    """Train and evaluate models using cross-validation."""

    preprocessor = build_preprocessor(X_train)

    models = get_models()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    results = []
    trained_pipelines = {}

    for name, model in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", model)
            ]
        )

        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        pipeline.fit(X_train, y_train)

        trained_pipelines[name] = pipeline

        results.append({
            "Model": name,
            "Accuracy": cv_results[
                "test_accuracy"
            ].mean(),

            "Precision": cv_results[
                "test_precision"
            ].mean(),

            "Recall": cv_results[
                "test_recall"
            ].mean(),

            "F1": cv_results[
                "test_f1"
            ].mean(),

            "ROC_AUC": cv_results[
                "test_roc_auc"
            ].mean()
        })

        print(
            f"Mean ROC-AUC: "
            f"{cv_results['test_roc_auc'].mean():.4f}"
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="ROC_AUC",
        ascending=False
    )

    return results_df, trained_pipelines


def save_best_model(results_df, trained_pipelines):
    """Save the best model based on cross-validation ROC-AUC."""

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    best_model_name = results_df.iloc[0]["Model"]

    best_model = trained_pipelines[best_model_name]

    model_path = MODEL_DIR / "best_model.joblib"

    joblib.dump(best_model, model_path)

    results_df.to_csv(
        MODEL_DIR / "model_comparison.csv",
        index=False
    )

    metadata = {
        "best_model": best_model_name,
        "selection_metric": "ROC-AUC",
        "cross_validation_folds": 5,
        "random_state": RANDOM_STATE
    }

    with open(
        REPORT_DIR / "model_metadata.json",
        "w"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\nBest model:", best_model_name)
    print("Model saved:", model_path)

    return best_model


def train_model():
    """Run complete model training workflow."""

    df = load_processed_data()

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = split_data(
        X, y
    )

    save_splits(
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\nTraining observations:", len(X_train))
    print("Testing observations:", len(X_test))

    results_df, trained_pipelines = train_models(
        X_train,
        y_train
    )

    print("\nModel comparison:")
    print(results_df.to_string(index=False))

    best_model = save_best_model(
        results_df,
        trained_pipelines
    )

    return best_model, results_df


if __name__ == "__main__":
    train_model()
