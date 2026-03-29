import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib, os, tarfile

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
columns = ["age","workclass","fnlwgt","education","education_num",
           "marital","occupation","relationship","race","sex",
           "capital_gain","capital_loss","hours","country","income"]
df = pd.read_csv(url, names=columns, skipinitialspace=True)

features = ["age","education_num","capital_gain","capital_loss","hours"]
X = df[features]
y = (df["income"] == ">50K").astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=20, max_depth=10, random_state=42)
model.fit(X_train, y_train)
print(f"Accuracy: {accuracy_score(y_test, model.predict(X_test)):.3f}")

os.makedirs("model_sklearn", exist_ok=True)

# Save with protocol=4 (compatible with Python 3.8+)
import pickle
with open("model_sklearn/model.pkl", "wb") as f:
    pickle.dump(model, f, protocol=4)

# Also copy inference script
with open("model_sklearn/inference.py", "w") as f:
    f.write('''import pickle, json, numpy as np, os

def model_fn(model_dir):
    with open(os.path.join(model_dir, "model.pkl"), "rb") as f:
        return pickle.load(f)

def input_fn(request_body, content_type):
    data = json.loads(request_body)
    return np.array(data["features"]).reshape(1, -1)

def predict_fn(input_data, model):
    return model.predict(input_data).tolist()

def output_fn(prediction, accept):
    return json.dumps({"prediction": prediction[0]})
''')

with tarfile.open("sklearn-model.tar.gz", "w:gz") as tar:
    tar.add("model_sklearn/model.pkl", arcname="model.pkl")
    tar.add("model_sklearn/inference.py", arcname="inference.py")

size_kb = os.path.getsize("sklearn-model.tar.gz") / 1024
print(f"Model saved: {size_kb:.0f} KB")
