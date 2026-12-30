"""The original RCA Activity 01 regression pipeline."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path(__file__).resolve().parent / "laptop_price_dataset.csv"
FEATURES = ["Brand", "RAM_GB", "SSD_GB", "Processor_Gen", "Processor_Speed_GHz", "Graphics_GB"]
TARGET = "Price_INR"


def train_model():
    data = pd.read_csv(DATA_PATH)
    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    preprocessor = ColumnTransformer([
        ("brand", OneHotEncoder(handle_unknown="ignore"), ["Brand"]),
        ("numbers", "passthrough", FEATURES[1:]),
    ])
    model = Pipeline([
        ("preprocessing", preprocessor),
        ("regression", LinearRegression()),
    ])
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    mse = mean_squared_error(y_test, prediction)
    metrics = {
        "mae": float(mean_absolute_error(y_test, prediction)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_test, prediction)),
    }
    comparison = pd.DataFrame({
        "Actual Price": y_test.to_numpy(),
        "Predicted Price": prediction,
    })
    comparison["Absolute Error"] = (
        comparison["Actual Price"] - comparison["Predicted Price"]
    ).abs()
    return model, data, metrics, comparison


def predict_price(model, specs):
    return float(model.predict(pd.DataFrame([specs], columns=FEATURES))[0])
