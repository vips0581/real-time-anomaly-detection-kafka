from fastapi import FastAPI
from app.model import load_model
from app.schema import SensorEvent
import pandas as pd

app = FastAPI()

model = load_model()

@app.get("/")
def home():
    return {"status": "Anomaly Detection API Running"}

@app.post("/score")
def score_event(event: SensorEvent):
    df = pd.DataFrame([event.dict()])
    df = df.drop("sensor_id", axis=1)

    prediction = model.predict(df)[0]
    anomaly = True if prediction == -1 else False

    return {"anomaly": anomaly}