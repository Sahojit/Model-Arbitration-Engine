
import pickle, json, numpy as np, os

def model_fn(model_dir):
    with open(os.path.join(model_dir, "model.pkl"), "rb") as f:
        return pickle.load(f)

def input_fn(request_body, content_type):
    data = json.loads(request_body)
    return np.array(data["features"]).reshape(1, -1)

def predict_fn(input_data, model):
    prediction = model.predict(input_data).tolist()
    proba = model.predict_proba(input_data).tolist()[0]
    return {"prediction": prediction[0], "confidence": max(proba)}

def output_fn(prediction, accept):
    return json.dumps(prediction)
