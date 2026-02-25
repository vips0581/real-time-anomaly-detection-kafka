import json
import time
import random
import os
from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable

KAFKA_SERVER = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")

# Retry connection
while True:
    try:
        producer = KafkaProducer(
            bootstrap_servers=KAFKA_SERVER,
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )
        print("Producer connected to Kafka!")
        break
    except NoBrokersAvailable:
        print("Kafka not ready for producer. Retrying in 5 seconds...")
        time.sleep(5)


def generate_event():
    return {
        "sensor_id": random.randint(1, 50),
        "temperature": random.uniform(20, 120),
        "pressure": random.uniform(1, 10),
        "vibration": random.uniform(0, 5)
    }


while True:
    event = generate_event()
    producer.send("sensor-events", event)
    print("Produced:", event)
    time.sleep(1)