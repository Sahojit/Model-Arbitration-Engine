
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle, os, numpy as np

if __name__ == "__main__":
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    columns = ["age","workclass","fnlwgt","education","education_num",
               "marital","occupation","relationship","race","sex",
               "capital_gain","capital_loss","hours","country","income"]
    df = pd.read_csv(url, names=columns, skipinitialspace=True)
    features = ["age","education_num","capital_gain","capital_loss","hours"]
    X = df[features].values
    y = (df["income"] == ">50K").astype(int).values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=20, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    print(f"Accuracy: {accuracy_score(y_test, model.predict(X_test)):.3f}")
    model_dir = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
    with open(os.path.join(model_dir, "model.pkl"), "wb") as mf:
        pickle.dump(model, mf)
    print("Model saved!")
