import boto3, time

region = "ap-south-1"
role = "arn:aws:iam::232621644490:role/SageMakerExecutionRole"
bucket = "sahojit-arbitration-engine"
sm = boto3.client("sagemaker", region_name=region)

print("Creating model...")
sm.create_model(
    ModelName="sklearn-arbitration-model",
    PrimaryContainer={
        "Image": "720646828776.dkr.ecr.ap-south-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3",
        "ModelDataUrl": f"s3://{bucket}/models/sklearn-model.tar.gz",
        "Environment": {
            "SAGEMAKER_PROGRAM": "inference.py",
            "SAGEMAKER_SUBMIT_DIRECTORY": f"s3://{bucket}/models/sklearn-model.tar.gz"
        }
    },
    ExecutionRoleArn=role
)

print("Creating endpoint config...")
sm.create_endpoint_config(
    EndpointConfigName="sklearn-arbitration-config",
    ProductionVariants=[{
        "VariantName": "main",
        "ModelName": "sklearn-arbitration-model",
        "InstanceType": "ml.t2.medium",
        "InitialInstanceCount": 1
    }]
)

print("Creating endpoint... this takes 5-8 minutes")
sm.create_endpoint(
    EndpointName="sklearn-arbitration",
    EndpointConfigName="sklearn-arbitration-config"
)

while True:
    resp = sm.describe_endpoint(EndpointName="sklearn-arbitration")
    status = resp["EndpointStatus"]
    print(f"Status: {status}")
    if status == "InService":
        print("Endpoint is LIVE!")
        break
    elif status == "Failed":
        print("FAILED:", resp.get("FailureReason", ""))
        break
    time.sleep(30)
