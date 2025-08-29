#!/bin/bash
set -e

echo "Starting Demand Forecasting Model Training..."
echo "=============================================="

# Wait for MLflow to be ready
echo "Waiting for MLflow to be available..."
while ! curl -f http://mlflow:5000/health 2>/dev/null; do
    echo "Waiting for MLflow..."
    sleep 5
done
echo "MLflow is ready!"

# Create necessary directories
mkdir -p data models logs plots

# Set up logging
export PYTHONUNBUFFERED=1
export TF_CPP_MIN_LOG_LEVEL=2

# Run the training pipeline
echo "Starting model training pipeline..."
python src/train_model.py

echo "Training completed successfully!"
echo "Model artifacts saved in /app/models"
echo "Plots saved in /app/plots"
echo "=============================================="
