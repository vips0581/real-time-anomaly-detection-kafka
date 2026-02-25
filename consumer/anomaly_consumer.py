import json
import os
import time
from kafka import KafkaConsumer, KafkaProducer
from kafka.errors import NoBrokersAvailable
from app.model import load_model
import pandas as pd

KAFKA_SERVER = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")

# Retry logic
while True:
    try:
        consumer = KafkaConsumer(
            'sensor-events',
            bootstrap_servers=KAFKA_SERVER,
            value_deserializer=lambda x: json.loads(x.decode('utf-8')),
            auto_offset_reset='earliest'
        )

        producer = KafkaProducer(
            bootstrap_servers=KAFKA_SERVER,
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )

        print("Connected to Kafka!")
        break

    except NoBrokersAvailable:
        print("Kafka not ready. Retrying in 5 seconds...")
        time.sleep(5)

model = load_model()

print("Consumer started...")

for message in consumer:
    event = message.value
    df = pd.DataFrame([event]).drop("sensor_id", axis=1)

    prediction = model.predict(df)[0]

    if prediction == -1:
        producer.send("anomaly-alerts", event)
        print("🚨 ALERT:", event)
    else:
        print("Normal:", event)