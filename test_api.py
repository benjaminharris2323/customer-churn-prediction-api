import requests


BASE_URL = "http://127.0.0.1:8000"


def test_root():
    """Test the root endpoint."""
    response = requests.get(f"{BASE_URL}/")

    assert response.status_code == 200

    print("Root endpoint passed.")
    print(response.json())


def test_prediction():
    """Test the prediction endpoint."""

    payload = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 79.85,
        "TotalCharges": 958.2
    }

    response = requests.post(
        f"{BASE_URL}/predict",
        json=payload,
    )

    assert response.status_code == 200

    prediction = response.json()

    print("\nPrediction endpoint passed.")
    print(prediction)

    assert "prediction" in prediction
    assert "churn_probability" in prediction
    assert "churn_label" in prediction


if __name__ == "__main__":
    print("Running API tests...\n")

    test_root()
    test_prediction()

    print("\nAll API tests passed successfully!")