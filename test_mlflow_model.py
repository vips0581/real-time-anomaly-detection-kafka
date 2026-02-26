import mlflow.pyfunc
import pandas as pd

# Load model using alias
model = mlflow.pyfunc.load_model(
    model_uri="models:/AnomalyDetectionModel@production"
)

print("Model loaded successfully!")

# Create sample test data
data = pd.DataFrame([{
    "temperature": 120,
    "pressure": 9,
    "vibration": 4
}])

# Run prediction
prediction = model.predict(data)

print("Prediction:", prediction)