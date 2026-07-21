from pathlib import Path

# ==========================
# Project Root
# ==========================

BASE_DIR = Path(__file__).resolve().parent.parent

# ==========================
# Data Paths
# ==========================

RAW_DATA_DIR = BASE_DIR / "data" / "raw"

PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

DATA_PATH = RAW_DATA_DIR / "Chocolate Sales.csv"

# ==========================
# Model Paths
# ==========================

MODELS_DIR = BASE_DIR / "models"

MODEL_PATH = MODELS_DIR / "xgboost_model.pkl"

# ==========================
# Output Paths
# ==========================

OUTPUT_DIR = BASE_DIR / "outputs"

# ==========================
# Training Parameters
# ==========================

TARGET = "Amount"

TEST_SIZE = 0.20

RANDOM_STATE = 42