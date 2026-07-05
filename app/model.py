from pathlib import Path
import joblib

MODEL_PATH = Path("models/churn_model.pkl")
COLUMNS_PATH = Path("models/model_columns.pkl")


def load_model():
    """Load the trained customer churn prediction model."""
    return joblib.load(MODEL_PATH)


def load_columns():
    """Load the feature columns used during training."""
    return joblib.load(COLUMNS_PATH)