import json
import joblib

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay
)

from src.config import (
    MODEL_PATH,
    X_TEST_PATH,
    Y_TEST_PATH,
    METRICS_DIR,
    FIGURE_DIR,
    create_project_directories
)


def evaluate_model():

    """
    Evaluate the trained Random Forest model
    using the independent test dataset.
    """

    create_project_directories()

    # Check whether required files exist
    required_files = [
        MODEL_PATH,
        X_TEST_PATH,
        Y_TEST_PATH
    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    # Load trained model
    model = joblib.load(
        MODEL_PATH
    )

    # Load test dataset
    X_test = pd.read_csv(
        X_TEST_PATH
    )

    y_test = pd.read_csv(
        Y_TEST_PATH
    )["target"].astype(int)

    # Generate predictions
    y_pred = model.predict(
        X_test
    )

    # Predicted probabilities
    y_probability = model.predict_proba(
        X_test
    )[:, 1]

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    ).ravel()

    # Specificity
    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    # Evaluation metrics
    metrics = {

        "accuracy": float(
            accuracy_score(y_test, y_pred)
        ),

        "precision": float(
            precision_score(
                y_test,
                y_pred,
                zero_division=0
            )
        ),

        "recall_sensitivity": float(
            recall_score(
                y_test,
                y_pred,
                zero_division=0
            )
        ),

        "specificity": float(
            specificity
        ),

        "f1_score": float(
            f1_score(
                y_test,
                y_pred,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_test,
                y_probability
            )
        ),

        "true_negatives": int(tn),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "true_positives": int(tp)

    }

    # Save metrics
    metrics_path = (
        METRICS_DIR / "model_metrics.json"
    )

    with open(
        metrics_path,
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # Classification report
    report = classification_report(

        y_test,

        y_pred,

        target_names=[
            "No heart disease",
            "Heart disease"
        ],

        zero_division=0

    )

    report_path = (
        METRICS_DIR / "classification_report.txt"
    )

    with open(
        report_path,
        "w"
    ) as file:

        file.write(report)

    # Confusion matrix visualization
    plt.figure(
        figsize=(7, 6)
    )

    sns.heatmap(

        [[tn, fp], [fn, tp]],

        annot=True,

        fmt="d",

        cmap="Blues",

        xticklabels=[
            "Predicted 0",
            "Predicted 1"
        ],

        yticklabels=[
            "Actual 0",
            "Actual 1"
        ]

    )

    plt.title(
        "Random Forest - Confusion Matrix"
    )

    plt.xlabel(
        "Predicted label"
    )

    plt.ylabel(
        "Actual label"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # ROC curve
    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    RocCurveDisplay.from_predictions(

        y_test,

        y_probability,

        ax=ax

    )

    ax.set_title(
        "Random Forest - ROC Curve"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "roc_curve.png",
        dpi=300
    )

    plt.close(fig)

    # Display metrics
    print("\nMODEL EVALUATION RESULTS")

    print("------------------------")

    for name, value in metrics.items():

        if isinstance(value, float):

            print(
                f"{name}: {value:.4f}"
            )

        else:

            print(
                f"{name}: {value}"
            )

    print("\nCLASSIFICATION REPORT")

    print(report)

    print("\nEvaluation completed.")

    return metrics


if __name__ == "__main__":

    evaluate_model()