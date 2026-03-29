import boto3, time, os, tarfile, subprocess

region = "ap-south-1"
role = "arn:aws:iam::232621644490:role/SageMakerExecutionRole"
bucket = "sahojit-arbitration-engine"
sm = boto3.client("sagemaker", region_name=region)

os.makedirs("src_xgb", exist_ok=True)

with open("src_xgb/train.py", "w") as f:
    f.write("""
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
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

    model = GradientBoostingClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    print(f"Accuracy: {accuracy_score(y_test, model.predict(X_test)):.3f}")

    model_dir = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
    with open(os.path.join(model_dir, "model.pkl"), "wb") as mf:
        pickle.dump(model, mf)
    print("GradientBoosting model saved!")
""")

with open("src_xgb/inference.py", "w") as f:
    f.write("""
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
""")

with tarfile.open("sourcedir_xgb.tar.gz", "w:gz") as tar:
    tar.add("src_xgb/train.py", arcname="train.py")
    tar.add("src_xgb/inference.py", arcname="inference.py")

subprocess.run(["aws", "s3", "cp", "sourcedir_xgb.tar.gz", f"s3://{bucket}/code/"], check=True)

job_name = f"xgboost-training-{int(time.time())}"
print(f"Starting training job: {job_name}")

sm.create_training_job(
    TrainingJobName=job_name,
    AlgorithmSpecification={
        "TrainingImage": "720646828776.dkr.ecr.ap-south-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3",
        "TrainingInputMode": "File"
    },
    RoleArn=role,
    HyperParameters={
        "sagemaker_program": "train.py",
        "sagemaker_submit_directory": f"s3://{bucket}/code/sourcedir_xgb.tar.gz"
    },
    OutputDataConfig={
        "S3OutputPath": f"s3://{bucket}/models/"
    },
    ResourceConfig={
        "InstanceType": "ml.m5.large",
        "InstanceCount": 1,
        "VolumeSizeInGB": 10
    },
    StoppingCondition={"MaxRuntimeInSeconds": 600}
)

print("Training... this takes 3-5 minutes")
while True:
    resp = sm.describe_training_job(TrainingJobName=job_name)
    status = resp["TrainingJobStatus"]
    print(f"Training status: {status}")
    if status == "Completed":
        model_artifact = resp["ModelArtifacts"]["S3ModelArtifacts"]
        print(f"Model artifact: {model_artifact}")
        break
    elif status == "Failed":
        print("FAILED:", resp.get("FailureReason", ""))
        exit(1)
    time.sleep(20)

print("Creating model...")
sm.create_model(
    ModelName="xgboost-arbitration-model",
    PrimaryContainer={
        "Image": "720646828776.dkr.ecr.ap-south-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3",
        "ModelDataUrl": model_artifact,
        "Environment": {
            "SAGEMAKER_PROGRAM": "inference.py",
            "SAGEMAKER_SUBMIT_DIRECTORY": f"s3://{bucket}/code/sourcedir_xgb.tar.gz"
        }
    },
    ExecutionRoleArn=role
)

print("Creating endpoint config...")
sm.create_endpoint_config(
    EndpointConfigName="xgboost-arbitration-config",
    ProductionVariants=[{
        "VariantName": "main",
        "ModelName": "xgboost-arbitration-model",
        "InstanceType": "ml.t2.medium",
        "InitialInstanceCount": 1
    }]
)

print("Creating endpoint... this takes 5-8 minutes")
sm.create_endpoint(
    EndpointName="xgboost-arbitration",
    EndpointConfigName="xgboost-arbitration-config"
)

while True:
    resp = sm.describe_endpoint(EndpointName="xgboost-arbitration")
    status = resp["EndpointStatus"]
    print(f"Endpoint status: {status}")
    if status == "InService":
        print("XGBoost Endpoint is LIVE!")
        break
    elif status == "Failed":
        print("FAILED:", resp.get("FailureReason", ""))
        break
    time.sleep(30)
