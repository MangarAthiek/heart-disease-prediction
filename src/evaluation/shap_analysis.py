import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import (
    MODEL_PATH,
    X_TEST_PATH,
    FIGURE_DIR,
    create_project_directories
)


def get_positive_class_explanation(
    explainer,
    X_transformed
):

    """
    Obtain SHAP values for class 1:
    heart disease present.

    Handles common SHAP output formats.
    """

    explanation = explainer(
        X_transformed
    )

    # Some SHAP versions return a list,
    # one Explanation object per class.
    if isinstance(explanation, list):

        explanation = explanation[1]

    values = np.asarray(
        explanation.values
    )

    base_values = np.asarray(
        explanation.base_values
    )

    # Some newer SHAP versions return:
    # samples x features x classes.
    if values.ndim == 3:

        values = values[:, :, 1]

        if base_values.ndim == 2:

            base_values = base_values[:, 1]

        elif base_values.ndim == 1:

            base_values = base_values[1]

    # Build a consistent Explanation object.
    return shap.Explanation(

        values=values,

        base_values=base_values,

        data=explanation.data,

        feature_names=explanation.feature_names

    )


def run_shap_analysis(
    max_display=15
):

    """
    Perform global and local SHAP analysis
    on the trained Random Forest model.
    """

    create_project_directories()

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Trained model not found. "
            "Train the model before running SHAP."
        )

    if not X_TEST_PATH.exists():

        raise FileNotFoundError(
            "Test data not found."
        )

    # Load model and test dataset
    pipeline = joblib.load(
        MODEL_PATH
    )

    X_test = pd.read_csv(
        X_TEST_PATH
    )

    # Extract preprocessing and classifier
    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    random_forest = pipeline.named_steps[
        "classifier"
    ]

    # Transform test data using the fitted preprocessor
    X_transformed = preprocessor.transform(
        X_test
    )

    # SHAP TreeExplainer works on the fitted tree model.
    # Convert sparse output to dense for SHAP visualization.
    if hasattr(
        X_transformed,
        "toarray"
    ):

        X_transformed = X_transformed.toarray()

    # Get transformed feature names
    feature_names = (
        preprocessor.get_feature_names_out()
    )

    # Create SHAP explainer
    explainer = shap.TreeExplainer(
        random_forest
    )

    # Explain positive-class predictions
    explanation = get_positive_class_explanation(
        explainer,
        X_transformed
    )

    # Set transformed feature names
    explanation.feature_names = feature_names

    # -----------------------------------
    # 1. SHAP Summary Beeswarm Plot
    # -----------------------------------

    shap.plots.beeswarm(

        explanation,

        max_display=max_display,

        show=False

    )

    plt.title(
        "SHAP Summary Plot - Random Forest"
    )

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / "shap_summary_beeswarm.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    # -----------------------------------
    # 2. SHAP Feature Importance Plot
    # -----------------------------------

    shap.plots.bar(

        explanation,

        max_display=max_display,

        show=False

    )

    plt.title(
        "Mean Absolute SHAP Feature Importance"
    )

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / "shap_summary_bar.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    # -----------------------------------
    # 3. Individual SHAP Waterfall Plot
    # -----------------------------------

    observation_index = 0

    shap.plots.waterfall(

        explanation[observation_index],

        max_display=max_display,

        show=False

    )

    plt.title(
        "SHAP Waterfall Plot - Test Observation"
    )

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / "shap_waterfall.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    # -----------------------------------
    # 4. SHAP Numerical Feature Importance
    # -----------------------------------

    importance = pd.DataFrame({

        "feature": feature_names,

        "mean_absolute_shap": np.abs(
            explanation.values
        ).mean(axis=0)

    })

    importance = importance.sort_values(

        by="mean_absolute_shap",

        ascending=False

    )

    importance.to_csv(

        FIGURE_DIR / "shap_feature_importance.csv",

        index=False

    )

    print("\nSHAP ANALYSIS COMPLETED")

    print("\nTop SHAP features:")

    print(
        importance.head(max_display).to_string(
            index=False
        )
    )

    print("\nSHAP outputs saved to:")

    print(FIGURE_DIR)

    return explanation, importance


if __name__ == "__main__":

    run_shap_analysis()