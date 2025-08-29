"""
Integration tests for the FastAPI application.
"""

import pytest
import asyncio
from fastapi.testclient import TestClient
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.api.app import app, create_example_features

# Create test client
client = TestClient(app)

class TestAPIEndpoints:
    """Test API endpoint functionality."""
    
    def test_root_endpoint(self):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "Demand Forecasting API" in data["message"]
        assert "business_value" in data
    
    def test_health_endpoint(self):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "model_version" in data
    
    def test_model_info_endpoint(self):
        """Test model info endpoint."""
        response = client.get("/model/info")
        assert response.status_code == 200
        # Should work even if model is not loaded
    
    def test_predict_endpoint_structure(self):
        """Test predict endpoint structure (may fail if model not loaded)."""
        # Create example features
        example_features = [create_example_features()]
        
        payload = {
            "features": [example_features[0]] * 30  # Create sequence
        }
        
        response = client.post("/predict", json=payload)
        
        # Should either succeed or return 503 (service unavailable) if model not loaded
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "predicted_demand" in data
            assert "confidence_interval" in data
            assert "capacity_recommendation" in data
            assert "timestamp" in data
    
    def test_single_predict_endpoint_structure(self):
        """Test single prediction endpoint structure."""
        payload = {
            "demand_lag_1": 1000.0,
            "demand_lag_7": 950.0,
            "demand_lag_30": 900.0,
            "demand_rolling_mean_7": 980.0,
            "demand_rolling_mean_30": 1020.0,
            "demand_rolling_std_7": 45.0,
            "demand_rolling_std_30": 120.0,
            "day_of_week_sin": 0.5,
            "day_of_week_cos": 0.5,
            "month_sin": 0.8,
            "month_cos": 0.2,
            "is_weekend": 1,
            "is_holiday": 0,
            "temperature": 22.5,
            "capacity_utilization": 1.02
        }
        
        response = client.post("/predict/single", json=payload)
        
        # Should either succeed or return 503 if model not loaded
        assert response.status_code in [200, 503]
    
    def test_forecast_endpoint_structure(self):
        """Test forecast endpoint structure."""
        example_features = create_example_features()
        
        payload = {
            "historical_features": [example_features] * 30,
            "forecast_horizon": 7
        }
        
        response = client.post("/forecast", json=payload)
        
        # Should either succeed or return 503 if model not loaded
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "forecasted_demand" in data
            assert "forecast_dates" in data
            assert "total_expected_demand" in data
            assert "capacity_planning" in data
            assert len(data["forecasted_demand"]) == 7
            assert len(data["forecast_dates"]) == 7
    
    def test_capacity_optimize_endpoint_structure(self):
        """Test capacity optimization endpoint structure."""
        example_features = create_example_features()
        
        payload = {
            "historical_features": [example_features] * 30,
            "forecast_horizon": 14
        }
        
        response = client.post("/capacity/optimize", json=payload)
        
        # Should either succeed or return 503 if model not loaded
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "optimization_strategy" in data
            assert "recommendations" in data
            assert "business_impact" in data
            assert "forecast_summary" in data

class TestAPIValidation:
    """Test API input validation."""
    
    def test_invalid_forecast_horizon(self):
        """Test validation of forecast horizon bounds."""
        payload = {
            "historical_features": [[1, 2, 3] * 5] * 30,
            "forecast_horizon": 50  # Too large
        }
        
        response = client.post("/forecast", json=payload)
        assert response.status_code == 422  # Validation error
    
    def test_missing_required_fields(self):
        """Test handling of missing required fields."""
        payload = {
            "demand_lag_1": 1000.0,
            # Missing other required fields
        }
        
        response = client.post("/predict/single", json=payload)
        assert response.status_code == 422  # Validation error
    
    def test_invalid_data_types(self):
        """Test handling of invalid data types."""
        payload = {
            "features": "invalid_string"  # Should be list
        }
        
        response = client.post("/predict", json=payload)
        assert response.status_code == 422  # Validation error

class TestAPIPerformance:
    """Test API performance characteristics."""
    
    def test_health_endpoint_performance(self):
        """Test health endpoint response time."""
        import time
        
        start_time = time.time()
        response = client.get("/health")
        end_time = time.time()
        
        assert response.status_code == 200
        assert (end_time - start_time) < 1.0  # Should respond quickly
    
    def test_concurrent_requests(self):
        """Test handling of concurrent requests."""
        import threading
        import time
        
        def make_request():
            return client.get("/health")
        
        # Create multiple threads
        threads = []
        results = []
        
        def request_wrapper():
            result = make_request()
            results.append(result.status_code)
        
        # Start 5 concurrent requests
        for _ in range(5):
            thread = threading.Thread(target=request_wrapper)
            threads.append(thread)
            thread.start()
        
        # Wait for all threads to complete
        for thread in threads:
            thread.join()
        
        # All requests should succeed
        assert all(status == 200 for status in results)
        assert len(results) == 5

@pytest.fixture
def example_request_data():
    """Fixture providing example request data."""
    return {
        "single_prediction": {
            "demand_lag_1": 1000.0,
            "demand_lag_7": 950.0,
            "demand_lag_30": 900.0,
            "demand_rolling_mean_7": 980.0,
            "demand_rolling_mean_30": 1020.0,
            "demand_rolling_std_7": 45.0,
            "demand_rolling_std_30": 120.0,
            "day_of_week_sin": 0.5,
            "day_of_week_cos": 0.5,
            "month_sin": 0.8,
            "month_cos": 0.2,
            "is_weekend": 1,
            "is_holiday": 0,
            "temperature": 22.5,
            "capacity_utilization": 1.02
        },
        "forecast": {
            "historical_features": [create_example_features()] * 30,
            "forecast_horizon": 7
        }
    }

def test_api_response_formats(example_request_data):
    """Test that API responses have correct formats."""
    # Test single prediction response format
    response = client.post("/predict/single", json=example_request_data["single_prediction"])
    
    if response.status_code == 200:
        data = response.json()
        
        # Check required fields exist
        required_fields = ["predicted_demand", "confidence_interval", "capacity_recommendation", "timestamp"]
        for field in required_fields:
            assert field in data
        
        # Check data types
        assert isinstance(data["predicted_demand"], (int, float))
        assert isinstance(data["confidence_interval"], dict)
        assert "lower" in data["confidence_interval"]
        assert "upper" in data["confidence_interval"]
        assert isinstance(data["capacity_recommendation"], str)
        assert isinstance(data["timestamp"], str)

if __name__ == "__main__":
    pytest.main([__file__])
