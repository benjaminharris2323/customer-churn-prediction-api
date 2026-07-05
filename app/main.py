from fastapi import FastAPI
import pandas as pd

from app.schemas import CustomerData, PredictionResponse
from app.model import load_model, load_columns


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts whether a customer is likely to churn.",
    version="1.0.0",
)

# Load trained model and expected training columns when API starts
model = load_model()
model_columns = load_columns()


@app.get("/")
def root():
    return {
        "message": "Customer Churn Prediction API is running!"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerData):
    # Convert incoming request to a DataFrame
    input_df = pd.DataFrame([customer.model_dump()])

    # One-hot encode categorical variables
    input_encoded = pd.get_dummies(input_df, drop_first=True)

    # Align incoming data with training columns
    input_encoded = input_encoded.reindex(
        columns=model_columns,
        fill_value=0
    )

    # Generate prediction
    prediction = int(model.predict(input_encoded)[0])

    # Generate churn probability
    probability = float(model.predict_proba(input_encoded)[0][1])

    # Convert prediction into readable text
    churn_label = "Churn" if prediction == 1 else "No Churn"

    return PredictionResponse(
        prediction=prediction,
        churn_probability=round(probability, 4),
        churn_label=churn_label,
    )