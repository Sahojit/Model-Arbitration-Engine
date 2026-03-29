#!/bin/bash
echo "Tearing down Model Arbitration Engine..."

echo "Deleting SageMaker endpoints..."
aws sagemaker delete-endpoint --endpoint-name sklearn-arbitration --region ap-south-1 2>/dev/null
aws sagemaker delete-endpoint --endpoint-name xgboost-arbitration --region ap-south-1 2>/dev/null

echo "Endpoints deleted. Other resources (Lambda, DynamoDB, API Gateway) are free tier - no need to delete."
echo "Teardown complete!"
