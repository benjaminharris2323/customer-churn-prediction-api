import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


DATA_PATH = "data/raw/Telco-Customer-Churn.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "churn_model.pkl")
COLUMNS_PATH = os.path.join(MODEL_DIR, "model_columns.pkl")


def load_data(path: str) -> pd.DataFrame:
    """Load the raw customer churn dataset."""
    return pd.read_csv(path)


def preprocess_data(df: pd.DataFrame):
    """Clean and prepare the dataset for model training."""
    df = df.copy()

    df["TotalCharges"] = df["TotalCharges"].replace(" ", pd.NA)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"])
    df = df.dropna()

    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    X = pd.get_dummies(X, drop_first=True)

    return X, y


def train_model(X: pd.DataFrame, y: pd.Series) -> Pipeline:
    """Train the final Logistic Regression model."""
    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    random_state=42,
                    max_iter=1000,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    return pipeline


def save_model(
    model: Pipeline,
    columns: list[str],
    model_path: str,
    columns_path: str,
) -> None:
    """Save the trained model pipeline and expected feature columns."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(columns, columns_path)


def main() -> None:
    """Run the model training pipeline."""
    df = load_data(DATA_PATH)
    X, y = preprocess_data(df)
    model = train_model(X, y)

    save_model(
        model=model,
        columns=X.columns.tolist(),
        model_path=MODEL_PATH,
        columns_path=COLUMNS_PATH,
    )

    print(f"Model saved to {MODEL_PATH}")
    print(f"Model columns saved to {COLUMNS_PATH}")


if __name__ == "__main__":
    main()