# Real-Time Anomaly Detection System

## Overview

A containerized real-time anomaly detection pipeline using:

- Apache Kafka (KRaft mode)
- Docker Compose orchestration
- Isolation Forest (Scikit-learn)
- Python 3.12

## Architecture

Producer → Kafka → ML Consumer → Anomaly Topic

## Features

- Real-time event streaming
- ML inference on streaming data
- Resilient startup retry logic
- Dockerized microservices
- Topic-based alert publishing

## Tech Stack

- Python 3.12
- Kafka
- Docker
- Docker Compose
- Scikit-learn

## How To Run

```bash
docker compose up --build