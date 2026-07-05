# Customer Churn Prediction API

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-API-green)
![Docker](https://img.shields.io/badge/Docker-Container-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-orange)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end machine learning and MLOps project that predicts customer churn using the IBM Telco Customer Churn dataset. This repository demonstrates the complete lifecycle of a production-ready machine learning application, including exploratory data analysis, feature engineering, model development, API deployment with FastAPI, automated testing, Docker containerization, and continuous integration with GitHub Actions.

---

# Project Highlights

- End-to-end machine learning workflow
- Comprehensive exploratory data analysis (EDA)
- Feature engineering and preprocessing
- Five supervised machine learning classification models
- Objective model comparison using multiple evaluation metrics
- Production-ready FastAPI REST API
- Pydantic request and response validation
- Automated API testing
- Docker containerization
- GitHub Actions continuous integration workflow
- Business-focused interpretation of predictive results

---

# Project Overview

Customer churn is one of the most important business challenges for subscription-based companies. Identifying customers who are likely to leave enables organizations to proactively implement retention strategies, reduce revenue loss, and improve customer lifetime value.

This project begins with exploratory data analysis and model development inside Jupyter Notebook before transitioning into a production-style deployment pipeline. The best-performing model is serialized and exposed through a FastAPI REST API, tested automatically, containerized with Docker, and prepared for continuous integration using GitHub Actions.

---

# Business Problem

Customer acquisition is significantly more expensive than customer retention.

Accurately identifying customers at high risk of churn allows organizations to:

- Improve customer retention
- Reduce revenue loss
- Optimize marketing campaigns
- Target retention offers
- Increase customer lifetime value

---

# Dataset

**Dataset:** IBM Telco Customer Churn Dataset

The dataset contains customer demographic information, subscription services, billing information, payment methods, contract details, tenure, monthly charges, and churn status.

### Target Variable

**Churn**

- Yes
- No

---

# Technologies Used

## Machine Learning

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Jupyter Notebook

## MLOps

- FastAPI
- Pydantic
- Docker
- GitHub Actions
- Joblib
- Pytest
- Uvicorn

---

# Machine Learning Workflow

## 1. Data Cleaning

- Loaded the dataset
- Removed unnecessary columns
- Handled missing values
- Corrected data types

## 2. Exploratory Data Analysis

Customer churn was analyzed across:

- Contract Type
- Internet Service
- Payment Method
- Senior Citizen Status
- Customer Tenure
- Monthly Charges

## 3. Data Preprocessing

- One-hot encoding
- Feature scaling
- Train-test split

## 4. Model Development

Five supervised classification algorithms were trained and evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- Neural Network (Multi-Layer Perceptron)

## 5. Model Evaluation

Performance metrics included:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix
- ROC Curve

---

# Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|---------:|----------:|--------:|---------:|---------:|
| **Logistic Regression** | **0.804** | **0.648** | **0.575** | **0.609** | **0.836** |
| Random Forest | 0.790 | 0.626 | 0.519 | 0.567 | 0.816 |
| XGBoost | 0.771 | 0.576 | 0.527 | 0.550 | 0.811 |
| Neural Network | 0.763 | 0.560 | 0.503 | 0.530 | 0.777 |
| Decision Tree | 0.719 | 0.470 | 0.463 | 0.466 | 0.637 |

---

# Best Performing Model

Logistic Regression achieved the strongest overall predictive performance.

Reasons for selection:

- Highest Accuracy
- Highest Precision
- Highest Recall
- Highest F1 Score
- Highest ROC-AUC
- Excellent interpretability
- Strong business applicability

Although Random Forest, XGBoost, and Neural Networks can model more complex nonlinear relationships, Logistic Regression provided the best balance between predictive performance and interpretability for this dataset.

---

# Key Findings

The exploratory data analysis revealed several important business insights:

- Customers with month-to-month contracts experienced substantially higher churn rates.
- Customers paying by electronic check were considerably more likely to churn.
- Senior citizens exhibited noticeably higher churn rates than non-senior customers.
- Longer customer tenure was strongly associated with lower churn probability.
- Customers using automatic payment methods demonstrated better retention than manual payment methods.

---

# REST API

The trained model is deployed using **FastAPI**.

Available endpoints:

| Endpoint | Description |
|-----------|-------------|
| GET `/` | Health check |
| POST `/predict` | Predict customer churn |

Interactive API documentation is automatically generated using Swagger UI:

```
http://127.0.0.1:8000/docs
```

---

# Docker

Build the Docker image:

```bash
docker build -t churn-api .
```

Run the container:

```bash
docker run -p 8000:8000 churn-api
```

Open the API:

```
http://127.0.0.1:8000/docs
```

---

# Repository Structure

```text
customer-churn-prediction-api/

├── .github/
│   └── workflows/
│       └── ci.yml
│
├── app/
│   ├── main.py
│   ├── model.py
│   └── schemas.py
│
├── data/
│   └── raw/
│       └── Telco-Customer-Churn.csv
│
├── models/
│   ├── churn_model.pkl
│   └── model_columns.pkl
│
├── notebooks/
│   └── 01_model_training.ipynb
│
├── src/
│   └── train_model.py
│
├── test_api.py
├── Dockerfile
├── requirements.txt
├── .gitignore
├── README.md
└── LICENSE
```

---

# Continuous Integration

GitHub Actions automatically:

- Installs project dependencies
- Builds the project
- Runs automated API tests
- Validates the deployment pipeline

---

# Future Improvements

Potential enhancements include:

- Hyperparameter tuning
- SHAP model explainability
- Feature importance dashboards
- Cloud deployment (AWS, Azure, or GCP)
- Kubernetes deployment
- Automated model retraining pipeline
- MLflow experiment tracking

---

# Author

**Benjamin Harris**

Data Scientist

GitHub: https://github.com/benjaminharris2323

---

# License

This project is licensed under the MIT License.