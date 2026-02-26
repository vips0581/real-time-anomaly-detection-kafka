import json
import time
import os
import mlflow
import mlflow.pyfunc
from kafka import KafkaConsumer
from kafka.errors import NoBrokersAvailable

# --------------------------------------------------
# Configuration
# --------------------------------------------------

KAFKA_SERVER = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

MODEL_NAME = "AnomalyDetectionModel"
MODEL_ALIAS = "production"

# --------------------------------------------------
# Connect to Kafka with retry
# --------------------------------------------------

while True:
    try:
        consumer = KafkaConsumer(
            "sensor-events",
            bootstrap_servers=KAFKA_SERVER,
            value_deserializer=lambda x: json.loads(x.decode("utf-8")),
            auto_offset_reset="earliest",
            enable_auto_commit=True,
        )
        print("Connected to Kafka!")
        break
    except NoBrokersAvailable:
        print("Kafka not ready. Retrying in 5 seconds...")
        time.sleep(5)

# --------------------------------------------------
# Load Production Model from MLflow
# --------------------------------------------------

print("Loading model from MLflow...")

model = mlflow.pyfunc.load_model(
    model_uri=f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
)

print("Model loaded successfully!")

# --------------------------------------------------
# Download Training Statistics for Drift Detection
# --------------------------------------------------

print("Downloading training statistics...")

client = mlflow.tracking.MlflowClient()

model_version = client.get_model_version_by_alias(
    MODEL_NAME, MODEL_ALIAS
)

run_id = model_version.run_id

stats_path = mlflow.artifacts.download_artifacts(
    run_id=run_id,
    artifact_path="training_stats.json"
)

with open(stats_path, "r") as f:
    training_stats = json.load(f)

print("Training stats loaded!")

# --------------------------------------------------
# Drift Detection Logic
# --------------------------------------------------

def detect_drift(event, training_stats):
    drifted_features = []

    for feature in ["temperature", "pressure", "vibration"]:
        train_mean = training_stats[feature]["mean"]
        train_std = training_stats[feature]["std"]

        if train_std == 0:
            continue

        if abs(event[feature] - train_mean) > 3 * train_std:
            drifted_features.append(feature)

    return drifted_features


# --------------------------------------------------
# Start Consuming Messages
# --------------------------------------------------

print("Consumer started. Waiting for messages...")

for message in consumer:
    event = message.value

    # ---------------------------
    # Drift Detection
    # ---------------------------
    drifted = detect_drift(event, training_stats)

    if drifted:
        print(f"⚠️ DATA DRIFT detected in: {drifted}")

    # ---------------------------
    # Model Prediction
    # ---------------------------
    import pandas as pd

    FEATURE_COLUMNS = ["temperature", "pressure", "vibration"]

    input_df = pd.DataFrame([event])[FEATURE_COLUMNS]

    prediction = model.predict(input_df)[0]

    if prediction == -1:
        print(f"🚨 ALERT: {event}")
    else:
        print(f"Normal: {event}")