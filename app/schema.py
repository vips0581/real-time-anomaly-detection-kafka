from pydantic import BaseModel

class SensorEvent(BaseModel):
    sensor_id: int
    temperature: float
    pressure: float
    vibration: float