from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Data directories
DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"

PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Model directory
MODEL_DIR = PROJECT_ROOT / "models"

# Report directories
REPORT_DIR = PROJECT_ROOT / "reports"

FIGURE_DIR = REPORT_DIR / "figures"

METRICS_DIR = REPORT_DIR / "metrics"

# Dataset paths
RAW_DATA_PATH = RAW_DATA_DIR / "heart_disease_uci.csv"

CLEAN_DATA_PATH = (
    PROCESSED_DATA_DIR / "heart_disease_clean.csv"
)

# Model paths
MODEL_PATH = MODEL_DIR / "random_forest_pipeline.joblib"

METADATA_PATH = MODEL_DIR / "model_metadata.json"

# Test dataset paths
X_TEST_PATH = PROCESSED_DATA_DIR / "X_test.csv"

Y_TEST_PATH = PROCESSED_DATA_DIR / "y_test.csv"

# Reproducibility
RANDOM_STATE = 42

TEST_SIZE = 0.20

# Target variable
TARGET_COLUMN = "target"

# Categorical variables that may be numerically encoded
CATEGORICAL_FEATURES = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "thal"
]


def create_project_directories():

    directories = [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODEL_DIR,
        FIGURE_DIR,
        METRICS_DIR
    ]

    for directory in directories:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )