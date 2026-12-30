import argparse
import joblib
import pandas as pd

from src.config import MODEL_PATH


def predict_patient(patient):

    """
    Predict heart disease status for one patient.

    Parameters
    ----------
    patient : dict
        Dictionary containing all model predictor features.

    Returns
    -------
    dict
        Predicted class and estimated probability.
    """

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Trained model not found."
        )

    # Load trained pipeline
    model = joblib.load(
        MODEL_PATH
    )

    # Convert dictionary to DataFrame
    patient_df = pd.DataFrame(
        [patient]
    )

    # Expected feature columns
    expected_columns = list(
        model.feature_names_in_
    )

    # Validate missing columns
    missing_columns = [

        column for column in expected_columns

        if column not in patient_df.columns

    ]

    if missing_columns:

        raise ValueError(
            f"Missing required features: {missing_columns}"
        )

    # Validate unexpected columns
    extra_columns = [

        column for column in patient_df.columns

        if column not in expected_columns

    ]

    if extra_columns:

        raise ValueError(
            f"Unexpected features: {extra_columns}"
        )

    # Maintain original feature order
    patient_df = patient_df[
        expected_columns
    ]

    # Predict class
    prediction = int(
        model.predict(patient_df)[0]
    )

    # Predict probability
    probability = float(
        model.predict_proba(patient_df)[0, 1]
    )

    result = {

        "prediction": prediction,

        "prediction_label": (

            "Heart disease predicted"

            if prediction == 1

            else "No heart disease predicted"

        ),

        "probability_heart_disease": probability

    }

    return result


def main():

    parser = argparse.ArgumentParser(

        description="Heart disease prediction"

    )

    parser.add_argument(

        "--input",

        required=True,

        help="CSV file containing one patient record"

    )

    args = parser.parse_args()

    patient_df = pd.read_csv(
        args.input
    )

    if len(patient_df) != 1:

        raise ValueError(
            "Input file must contain exactly one row."
        )

    result = predict_patient(
        patient_df.iloc[0].to_dict()
    )

    print(result)


if __name__ == "__main__":

    main()