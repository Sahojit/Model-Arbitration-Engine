import joblib, json, numpy as np, os

def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.joblib"))

def input_fn(request_body, request_content_type):
    data = json.loads(request_body)
    return np.array(data["features"]).reshape(1, -1)

def predict_fn(input_data, model):
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)
    return {"prediction": int(prediction[0]),
            "confidence": float(max(probability[0]))}

def output_fn(prediction, accept):
    return json.dumps(prediction)
