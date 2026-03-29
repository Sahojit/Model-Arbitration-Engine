import json, time, boto3, random
from decimal import Decimal

sm = boto3.client("sagemaker-runtime", region_name="ap-south-1")
bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")
dynamodb = boto3.resource("dynamodb", region_name="ap-south-1")
table = dynamodb.Table("ModelPerformanceLedger")
cw = boto3.client("cloudwatch", region_name="ap-south-1")

EPSILON = 0.1

def classify_input(features):
    age, edu, cap_gain, cap_loss, hours = features
    if cap_gain > 5000:
        return "high-capital"
    elif edu >= 13:
        return "high-education"
    else:
        return "default"

def get_model_scores(category, latency_budget, cost_budget):
    models = ["sklearn", "xgboost", "bedrock"]
    scores = {}
    for model_id in models:
        try:
            resp = table.get_item(Key={"model_id": model_id, "input_category": category})
            if "Item" not in resp:
                resp = table.get_item(Key={"model_id": model_id, "input_category": "default"})
            item = resp.get("Item", {})
            lat = float(item.get("avg_latency_ms", 999))
            acc = float(item.get("avg_accuracy", 0.5))
            cost = float(item.get("avg_cost_usd", 0.01))
            if lat > latency_budget or cost > cost_budget:
                scores[model_id] = -1
                continue
            lat_score = 1 - (lat / latency_budget)
            cost_score = 1 - (cost / cost_budget)
            if latency_budget < 300:
                score = 0.3 * acc + 0.5 * lat_score + 0.2 * cost_score
            elif cost_budget < 0.0005:
                score = 0.3 * acc + 0.2 * lat_score + 0.5 * cost_score
            else:
                score = 0.5 * acc + 0.25 * lat_score + 0.25 * cost_score
            scores[model_id] = round(score, 4)
        except:
            scores[model_id] = -1
    return scores

def select_model(scores):
    eligible = {k: v for k, v in scores.items() if v >= 0}
    if not eligible:
        return "sklearn"
    if random.random() < EPSILON:
        return random.choice(list(eligible.keys()))
    return max(eligible, key=eligible.get)

def invoke_sklearn(features):
    resp = sm.invoke_endpoint(EndpointName="sklearn-arbitration", ContentType="application/json", Body=json.dumps({"features": features}))
    return json.loads(resp["Body"].read())

def invoke_xgboost(features):
    resp = sm.invoke_endpoint(EndpointName="xgboost-arbitration", ContentType="application/json", Body=json.dumps({"features": features}))
    return json.loads(resp["Body"].read())

def invoke_bedrock(features):
    age, edu, cap_gain, cap_loss, hours = features
    resp = bedrock.invoke_model(
        modelId="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        body=json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": f"Classify: age={age}, education_years={edu}, capital_gain={cap_gain}, capital_loss={cap_loss}, hours_per_week={hours}. Will income exceed 50K? Reply ONLY with JSON: {{\"prediction\": 0 or 1, \"confidence\": 0.0-1.0}}"}]
        })
    )
    text = json.loads(resp["body"].read())["content"][0]["text"]
    text = text.replace("```json", "").replace("```", "").strip()
    return json.loads(text)

INVOKE = {"sklearn": invoke_sklearn, "xgboost": invoke_xgboost, "bedrock": invoke_bedrock}
COST = {"sklearn": 0.00003, "xgboost": 0.00005, "bedrock": 0.001}

def publish_metrics(model_id, latency, cost):
    cw.put_metric_data(
        Namespace="ArbitrationEngine",
        MetricData=[
            {"MetricName": "Latency", "Dimensions": [{"Name": "Model", "Value": model_id}], "Value": latency, "Unit": "Milliseconds"},
            {"MetricName": "Cost", "Dimensions": [{"Name": "Model", "Value": model_id}], "Value": cost, "Unit": "None"},
            {"MetricName": "RequestCount", "Dimensions": [{"Name": "Model", "Value": model_id}], "Value": 1, "Unit": "Count"},
        ]
    )

def update_ledger(model_id, category, latency, alpha=0.1):
    try:
        resp = table.get_item(Key={"model_id": model_id, "input_category": category})
        current = resp.get("Item", {})
        old_lat = float(current.get("avg_latency_ms", latency))
        old_count = int(current.get("request_count", 0))
        table.put_item(Item={
            "model_id": model_id, "input_category": category,
            "avg_latency_ms": Decimal(str(round(alpha * latency + (1 - alpha) * old_lat, 2))),
            "avg_accuracy": current.get("avg_accuracy", Decimal("0.8")),
            "avg_cost_usd": Decimal(str(COST[model_id])),
            "request_count": old_count + 1
        })
    except Exception as e:
        print(f"Ledger update failed: {e}")

def lambda_handler(event, context):
    body = json.loads(event.get("body", "{}"))
    features = body.get("features", [39, 13, 2174, 0, 40])
    latency_budget = body.get("max_latency_ms", 2000)
    cost_budget = body.get("max_cost", 0.01)
    
    category = classify_input(features)
    scores = get_model_scores(category, latency_budget, cost_budget)
    chosen = select_model(scores)
    
    start = time.time()
    try:
        prediction = INVOKE[chosen](features)
    except Exception as e:
        for m in [x for x in ["sklearn", "xgboost", "bedrock"] if x != chosen]:
            try:
                chosen = m
                prediction = INVOKE[m](features)
                break
            except:
                continue
        else:
            return {"statusCode": 500, "body": json.dumps({"error": "All models failed"})}
    
    latency = round((time.time() - start) * 1000, 2)
    
    update_ledger(chosen, category, latency)
    publish_metrics(chosen, latency, COST[chosen])
    
    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps({
            "prediction": prediction,
            "model_used": chosen,
            "input_category": category,
            "latency_ms": latency,
            "estimated_cost": COST[chosen],
            "all_scores": scores
        })
    }
