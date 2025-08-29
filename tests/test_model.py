"""
Unit tests for demand forecasting model.
"""

import pytest
import numpy as np
import pandas as pd
import tempfile
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models.demand_forecaster import DemandForecaster, calculate_cycle_time_improvement
from src.data.data_processor import DemandDataProcessor

class TestDemandForecaster:
    """Test cases for DemandForecaster class."""
    
    def test_model_initialization(self):
        """Test model initialization with default parameters."""
        forecaster = DemandForecaster()
        assert forecaster.sequence_length == 30
        assert forecaster.n_features == 14
        assert forecaster.lstm_units == [64, 32]
        assert forecaster.dropout_rate == 0.2
        assert forecaster.learning_rate == 0.001
    
    def test_model_build(self):
        """Test model building."""
        forecaster = DemandForecaster(sequence_length=10, n_features=5)
        model = forecaster.build_model()
        
        assert model is not None
        assert forecaster.model is not None
        
        # Check input shape
        expected_input_shape = (None, 10, 5)
        assert model.layers[0].input_shape == expected_input_shape
    
    def test_prediction_shapes(self):
        """Test prediction output shapes."""
        forecaster = DemandForecaster(sequence_length=10, n_features=5)
        forecaster.build_model()
        
        # Create dummy input
        X_test = np.random.random((5, 10, 5))
        predictions = forecaster.predict(X_test)
        
        assert predictions.shape == (5,)
        assert all(isinstance(pred, (float, np.floating)) for pred in predictions)
    
    def test_future_demand_prediction(self):
        """Test future demand prediction functionality."""
        forecaster = DemandForecaster(sequence_length=5, n_features=3)
        forecaster.build_model()
        
        # Create dummy last sequence
        last_sequence = np.random.random((5, 3))
        future_predictions = forecaster.predict_future_demand(last_sequence, n_steps=3)
        
        assert future_predictions.shape == (3,)
        assert all(isinstance(pred, (float, np.floating)) for pred in future_predictions)

class TestDemandDataProcessor:
    """Test cases for DemandDataProcessor class."""
    
    def test_processor_initialization(self):
        """Test data processor initialization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            processor = DemandDataProcessor(data_path=temp_dir)
            assert processor.sequence_length == 30
            assert os.path.exists(temp_dir)
    
    def test_data_generation(self):
        """Test synthetic data generation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            processor = DemandDataProcessor(data_path=temp_dir)
            df = processor.download_retail_data()
            
            # Check data structure
            assert isinstance(df, pd.DataFrame)
            assert len(df) > 0
            assert 'demand' in df.columns
            assert 'date' in df.columns
            
            # Check data quality
            assert df['demand'].min() >= 0  # Non-negative demand
            assert not df['demand'].isna().any()  # No missing values
    
    def test_feature_engineering(self):
        """Test feature engineering pipeline."""
        with tempfile.TemporaryDirectory() as temp_dir:
            processor = DemandDataProcessor(data_path=temp_dir)
            df = processor.download_retail_data()
            df_processed = processor.clean_and_engineer_features(df)
            
            # Check engineered features
            expected_features = [
                'demand_lag_1', 'demand_lag_7', 'demand_lag_30',
                'demand_rolling_mean_7', 'demand_rolling_mean_30',
                'demand_rolling_std_7', 'demand_rolling_std_30',
                'day_of_week_sin', 'day_of_week_cos',
                'month_sin', 'month_cos',
                'is_weekend', 'is_holiday',
                'temperature', 'capacity_utilization'
            ]
            
            for feature in expected_features:
                assert feature in df_processed.columns
            
            assert len(processor.feature_columns) == len(expected_features)
    
    def test_sequence_creation(self):
        """Test sequence creation for LSTM."""
        with tempfile.TemporaryDirectory() as temp_dir:
            processor = DemandDataProcessor(data_path=temp_dir, sequence_length=5)
            df = processor.download_retail_data()
            df_processed = processor.clean_and_engineer_features(df)
            
            X, y = processor.create_sequences(df_processed)
            
            # Check shapes
            assert X.shape[1] == 5  # sequence_length
            assert X.shape[2] == len(processor.feature_columns)  # n_features
            assert len(X) == len(y)
            assert len(X) < len(df_processed)  # Should be smaller due to sequence creation

class TestBusinessImpactCalculations:
    """Test business impact calculation functions."""
    
    def test_cycle_time_improvement_calculation(self):
        """Test cycle time improvement calculation."""
        # Test normal case
        baseline_mae = 100.0
        model_mae = 60.0
        improvement = calculate_cycle_time_improvement(baseline_mae, model_mae)
        
        expected = ((100 - 60) / 100) * 100 * 0.3  # 12%
        assert improvement == expected
    
    def test_cycle_time_improvement_cap(self):
        """Test that cycle time improvement is capped at 25%."""
        baseline_mae = 100.0
        model_mae = 1.0  # Very good model
        improvement = calculate_cycle_time_improvement(baseline_mae, model_mae)
        
        assert improvement == 25.0  # Should be capped
    
    def test_zero_improvement(self):
        """Test case with no improvement."""
        baseline_mae = 100.0
        model_mae = 100.0
        improvement = calculate_cycle_time_improvement(baseline_mae, model_mae)
        
        assert improvement == 0.0

@pytest.fixture
def sample_data():
    """Fixture providing sample data for tests."""
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
    demand = np.random.normal(1000, 100, 100)
    
    return pd.DataFrame({
        'date': dates,
        'demand': demand,
        'day_of_week': dates.dayofweek,
        'month': dates.month,
        'is_weekend': (dates.dayofweek >= 5).astype(int)
    })

def test_end_to_end_pipeline(sample_data):
    """Test end-to-end pipeline with sample data."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Initialize components
        processor = DemandDataProcessor(data_path=temp_dir, sequence_length=5)
        forecaster = DemandForecaster(sequence_length=5, n_features=14)
        
        # Add required columns for processing
        sample_data['quarter'] = sample_data['date'].dt.quarter
        sample_data['is_holiday'] = 0
        sample_data['temperature'] = np.random.normal(20, 5, len(sample_data))
        
        # Add lagged features
        for lag in [1, 7, 30]:
            sample_data[f'demand_lag_{lag}'] = sample_data['demand'].shift(lag)
        
        # Add rolling features
        for window in [7, 30]:
            sample_data[f'demand_rolling_mean_{window}'] = sample_data['demand'].rolling(window=window).mean()
            sample_data[f'demand_rolling_std_{window}'] = sample_data['demand'].rolling(window=window).std()
        
        # Process data
        df_processed = processor.clean_and_engineer_features(sample_data)
        X, y = processor.create_sequences(df_processed)
        
        # Build and test model
        model = forecaster.build_model()
        
        # Test prediction (without training for speed)
        if len(X) > 0:
            prediction = forecaster.predict(X[:1])
            assert len(prediction) == 1
            assert isinstance(prediction[0], (float, np.floating))

if __name__ == "__main__":
    pytest.main([__file__])
