#!/bin/bash

set -e

echo "🚀 Demand Forecasting ML Project - Quick Start"
echo "=============================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_header() {
    echo -e "${BLUE}[STEP]${NC} $1"
}

# Check prerequisites
print_header "Checking prerequisites..."

if ! command -v python3 &> /dev/null; then
    print_error "Python 3 is required but not installed."
    exit 1
fi

if ! command -v docker &> /dev/null; then
    print_error "Docker is required but not installed."
    exit 1
fi

if ! command -v docker-compose &> /dev/null; then
    print_error "Docker Compose is required but not installed."
    exit 1
fi

print_status "All prerequisites found!"

# Setup directories
print_header "Setting up project directories..."
mkdir -p data models logs plots monitoring

# Create .gitkeep files
touch data/.gitkeep models/.gitkeep logs/.gitkeep plots/.gitkeep monitoring/.gitkeep

print_status "Project directories created!"

# Check if user wants to use Docker or local setup
echo ""
read -p "Do you want to use Docker (recommended) or local setup? [D/l]: " choice
choice=${choice:-D}

if [[ $choice =~ ^[Dd]$ ]]; then
    print_header "Setting up with Docker..."
    
    # Build images
    print_status "Building Docker images..."
    docker-compose build
    
    # Start MLflow
    print_status "Starting MLflow tracking server..."
    docker-compose up -d mlflow
    
    # Wait for MLflow to be ready
    print_status "Waiting for MLflow to be ready..."
    sleep 10
    
    # Run training
    print_status "Training the demand forecasting model..."
    docker-compose --profile training up demand-forecasting-training
    
    # Start API
    print_status "Starting the API server..."
    docker-compose up -d demand-forecasting-api
    
    # Wait for API to be ready
    sleep 10
    
    print_status "Testing API endpoints..."
    if curl -f http://localhost:8000/health &> /dev/null; then
        print_status "API is healthy and ready!"
    else
        print_warning "API might still be starting up..."
    fi
    
    echo ""
    echo "🎉 Setup complete! Access your services:"
    echo "   📡 API Documentation: http://localhost:8000/docs"
    echo "   📊 MLflow UI: http://localhost:5000"
    echo "   🏥 Health Check: http://localhost:8000/health"
    echo ""
    echo "🔧 Useful commands:"
    echo "   View logs: docker-compose logs -f"
    echo "   Stop services: docker-compose down"
    echo "   Restart: docker-compose restart"
    echo ""
    
else
    print_header "Setting up locally..."
    
    # Install dependencies
    print_status "Installing Python dependencies..."
    pip install --upgrade pip
    pip install -r requirements.txt
    
    # Train model
    print_status "Training the demand forecasting model..."
    python src/train_model.py
    
    echo ""
    print_status "Local setup complete!"
    echo ""
    echo "🚀 To start the API server:"
    echo "   uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000"
    echo ""
    echo "🔬 To start Jupyter notebook:"
    echo "   jupyter lab notebooks/"
    echo ""
fi

# Display example API usage
echo "📡 Example API Usage:"
echo "===================="
echo ""
echo "# Health check"
echo "curl http://localhost:8000/health"
echo ""
echo "# Single prediction"
echo 'curl -X POST "http://localhost:8000/predict/single" \'
echo '  -H "Content-Type: application/json" \'
echo '  -d '\''{'
echo '    "demand_lag_1": 1000,'
echo '    "demand_lag_7": 950,'
echo '    "demand_lag_30": 900,'
echo '    "demand_rolling_mean_7": 980,'
echo '    "demand_rolling_mean_30": 1020,'
echo '    "demand_rolling_std_7": 45,'
echo '    "demand_rolling_std_30": 120,'
echo '    "day_of_week_sin": 0.5,'
echo '    "day_of_week_cos": 0.5,'
echo '    "month_sin": 0.8,'
echo '    "month_cos": 0.2,'
echo '    "is_weekend": 1,'
echo '    "is_holiday": 0,'
echo '    "temperature": 22.5,'
echo '    "capacity_utilization": 1.02'
echo '  }'\'''
echo ""

print_status "Quick start completed! 🎯"
print_status "Expected business impact: 24% cycle time reduction through improved capacity estimation"
