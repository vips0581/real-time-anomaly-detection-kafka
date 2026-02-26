import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from mlflow.models.signature import infer_signature

# --------------------------------------------------
# Configuration
# --------------------------------------------------

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("anomaly_detection_experiment")

# --------------------------------------------------
# Generate Synthetic Labeled Dataset
# --------------------------------------------------

def generate_data(n_normal=1000, n_anomaly=100):
    np.random.seed(42)

    normal = pd.DataFrame({
        "temperature": np.random.normal(50, 5, n_normal),
        "pressure": np.random.normal(5, 1, n_normal),
        "vibration": np.random.normal(2, 0.5, n_normal),
        "label": 0
    })

    anomaly = pd.DataFrame({
        "temperature": np.random.uniform(10, 120, n_anomaly),
        "pressure": np.random.uniform(0, 10, n_anomaly),
        "vibration": np.random.uniform(0, 5, n_anomaly),
        "label": 1
    })

    data = pd.concat([normal, anomaly]).sample(frac=1).reset_index(drop=True)
    return data


# --------------------------------------------------
# Training + Evaluation
# --------------------------------------------------

with mlflow.start_run() as run:

    data = generate_data()

    X = data[["temperature", "pressure", "vibration"]]
    y = data["label"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    contamination = 0.1

    model = IsolationForest(
        contamination=contamination,
        random_state=42
    )

    model.fit(X_train)

    # --------------------------------------------------
    # Validation Evaluation
    # --------------------------------------------------

    preds = model.predict(X_val)

    # IsolationForest outputs:
    # -1 → anomaly
    #  1 → normal
    preds_binary = np.where(preds == -1, 1, 0)

    f1 = f1_score(y_val, preds_binary)

    print("F1 Score:", f1)
    print(classification_report(y_val, preds_binary))

    # Log metrics
    mlflow.log_param("contamination", contamination)
    mlflow.log_metric("f1_score", f1)

    # Log confusion matrix
    cm = confusion_matrix(y_val, preds_binary)
    mlflow.log_dict(
        {
            "confusion_matrix": cm.tolist()
        },
        "confusion_matrix.json"
    )

    # --------------------------------------------------
    # Log Training Stats for Drift Detection
    # --------------------------------------------------

    stats = X_train.describe().to_dict()
    mlflow.log_dict(stats, "training_stats.json")

    # --------------------------------------------------
    # Log Model with Signature
    # --------------------------------------------------

    signature = infer_signature(X_train, model.predict(X_train))

    mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        signature=signature
    )

    model_uri = f"runs:/{run.info.run_id}/model"

    mlflow.register_model(
        model_uri=model_uri,
        name="AnomalyDetectionModel"
    )

    print("Model trained, evaluated, and registered successfully.")