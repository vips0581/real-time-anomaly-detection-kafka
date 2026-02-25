import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import joblib
import os

MODEL_PATH = "models/anomaly_model.pkl"

def train_model():
    np.random.seed(42)

    normal_data = pd.DataFrame({
        "temperature": np.random.normal(50, 5, 1000),
        "pressure": np.random.normal(5, 1, 1000),
        "vibration": np.random.normal(2, 0.5, 1000)
    })

    model = IsolationForest(contamination=0.05)
    model.fit(normal_data)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("Model trained and saved.")

def load_model():
    return joblib.load(MODEL_PATH)