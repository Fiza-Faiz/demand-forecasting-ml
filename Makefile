# Demand Forecasting ML Project Makefile

.PHONY: help install clean test train api docker-build docker-run format lint

# Default target
help:
	@echo "Available targets:"
	@echo "  install        - Install dependencies"
	@echo "  clean          - Clean generated files"
	@echo "  test           - Run unit tests"
	@echo "  train          - Train the ML model"
	@echo "  api            - Start the API server"
	@echo "  docker-build   - Build Docker images"
	@echo "  docker-run     - Run with Docker Compose"
	@echo "  format         - Format code with black"
	@echo "  lint           - Run code linting"
	@echo "  jupyter        - Start Jupyter notebook"

# Install dependencies
install:
	pip install --upgrade pip
	pip install -r requirements.txt

# Clean generated files
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	rm -rf data/*.csv data/*.joblib
	rm -rf models/*.h5 models/*.joblib
	rm -rf plots/*.png
	rm -rf logs/*.log
	rm -rf .pytest_cache
	rm -rf htmlcov
	rm -rf .coverage

# Run tests
test:
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing

# Train model
train:
	python src/train_model.py

# Start API server
api:
	uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000

# Build Docker images
docker-build:
	docker-compose build

# Run with Docker Compose (API + MLflow)
docker-run:
	docker-compose up -d demand-forecasting-api mlflow

# Run training with Docker
docker-train:
	docker-compose --profile training up demand-forecasting-training

# Start development environment (with Jupyter)
docker-dev:
	docker-compose --profile development up -d

# Format code
format:
	black src/
	black tests/

# Lint code
lint:
	flake8 src/ --count --select=E9,F63,F7,F82 --show-source --statistics
	flake8 src/ --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics

# Start Jupyter notebook
jupyter:
	jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root

# Quick demo (train and start API)
demo: clean install train api

# Production deployment
deploy-prod:
	docker-compose --profile production up -d

# Stop all services
stop:
	docker-compose down

# View logs
logs:
	docker-compose logs -f

# Show project status
status:
	@echo "Project Status:"
	@echo "==============="
	@echo "Data files:"
	@ls -la data/ 2>/dev/null || echo "  No data directory"
	@echo "Model files:"
	@ls -la models/ 2>/dev/null || echo "  No models directory"
	@echo "Docker containers:"
	@docker-compose ps 2>/dev/null || echo "  Docker Compose not running"
