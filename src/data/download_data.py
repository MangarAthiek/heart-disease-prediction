
"""
Download the Heart Disease dataset from Kaggle.

Source:
https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data
"""

from pathlib import Path
import shutil
import kagglehub


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def download_dataset():
    """Download the dataset and save its original CSV file."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading Heart Disease dataset...")

    # Download latest Kaggle dataset
    download_path = kagglehub.dataset_download(
        "redwankarimsony/heart-disease-data"
    )

    download_path = Path(download_path)

    print(f"Downloaded dataset location: {download_path}")

    # Locate CSV files
    csv_files = list(download_path.rglob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            "No CSV file was found in the downloaded dataset."
        )

    # Prefer the expected dataset filename
    source_file = next(
        (
            file for file in csv_files
            if file.name == "heart_disease_uci.csv"
        ),
        csv_files[0]
    )

    destination = RAW_DATA_DIR / source_file.name

    # Copy original dataset into project
    shutil.copy2(source_file, destination)

    print(f"Original dataset saved to: {destination}")

    return destination


if __name__ == "__main__":
    download_dataset()
