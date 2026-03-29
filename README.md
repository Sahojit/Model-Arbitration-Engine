# Real-Time Model Arbitration Engine

Intelligent multi-model routing on AWS with adaptive learning. Routes inference requests across sklearn, XGBoost, and Claude Haiku 4.5 based on cost, latency, and accuracy constraints.

## Architecture

Client -> API Gateway -> Lambda Arbitrator -> Decision Engine -> sklearn / XGBoost / Bedrock

## Key Features

- Intelligent routing with weighted scoring
- Adaptive learning with EWMA
- Model fallback on failure
- Epsilon-greedy exploration (10%)
- CloudWatch monitoring dashboard

## Sample Request

curl -X POST https://lo8rla0ou0.execute-api.ap-south-1.amazonaws.com/dev/predict -H "Content-Type: application/json" -d '{"features": [39, 13, 2174, 0, 40], "max_latency_ms": 2000, "max_cost": 0.01}'
