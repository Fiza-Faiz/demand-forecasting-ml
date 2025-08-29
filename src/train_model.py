"""
Training script for demand forecasting model.
Orchestrates data processing, model training, and evaluation.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.data_processor import DemandDataProcessor
from src.models.demand_forecaster import DemandForecaster, calculate_cycle_time_improvement
import numpy as np
import pandas as pd
import joblib
import logging
import matplotlib.pyplot as plt
from datetime import datetime
import mlflow
import mlflow.tensorflow
from typing import Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    """
    Complete training pipeline for demand forecasting model.
    """
    
    def __init__(self, 
                 data_path: str = "data/",
                 model_path: str = "models/",
                 sequence_length: int = 30):
        self.data_path = data_path
        self.model_path = model_path
        self.sequence_length = sequence_length
        
        os.makedirs(self.data_path, exist_ok=True)
        os.makedirs(self.model_path, exist_ok=True)
        
    def run_training_pipeline(self) -> Dict:
        """
        Execute complete training pipeline.
        """
        logger.info("Starting complete training pipeline...")
        
        # Initialize MLflow experiment
        mlflow.set_experiment("demand_forecasting")
        
        with mlflow.start_run():
            # Step 1: Data Processing
            logger.info("Step 1: Processing data...")
            processor = DemandDataProcessor(
                data_path=self.data_path,
                sequence_length=self.sequence_length
            )
            data_splits = processor.process_all_data()
            
            # Log data parameters
            mlflow.log_param("sequence_length", self.sequence_length)
            mlflow.log_param("train_samples", len(data_splits['X_train']))
            mlflow.log_param("val_samples", len(data_splits['X_val']))
            mlflow.log_param("test_samples", len(data_splits['X_test']))
            
            # Step 2: Model Building and Training
            logger.info("Step 2: Building and training model...")
            forecaster = DemandForecaster(
                sequence_length=self.sequence_length,
                n_features=len(processor.feature_columns)
            )
            
            # Log model parameters
            mlflow.log_param("lstm_units", forecaster.lstm_units)
            mlflow.log_param("dropout_rate", forecaster.dropout_rate)
            mlflow.log_param("learning_rate", forecaster.learning_rate)
            
            model = forecaster.build_model()
            
            # Train model
            training_history = forecaster.train(
                data_splits['X_train'], data_splits['y_train'],
                data_splits['X_val'], data_splits['y_val'],
                epochs=50,  # Reduced for demo
                batch_size=32,
                model_save_path=self.model_path
            )
            
            # Step 3: Model Evaluation
            logger.info("Step 3: Evaluating model...")
            metrics, y_pred = forecaster.evaluate(
                data_splits['X_test'], 
                data_splits['y_test']
            )
            
            # Log metrics
            mlflow.log_metrics(metrics)
            
            # Calculate cycle time improvement
            cycle_time_improvement = calculate_cycle_time_improvement(
                metrics['baseline_mae'], 
                metrics['mae']
            )
            
            logger.info(f"Estimated cycle time improvement: {cycle_time_improvement:.1f}%")
            mlflow.log_metric("cycle_time_improvement", cycle_time_improvement)
            
            # Step 4: Generate evaluation plots
            self._create_evaluation_plots(
                data_splits['y_test'], 
                y_pred, 
                forecaster,
                cycle_time_improvement
            )
            
            # Step 5: Save model artifacts
            model_artifacts = self._save_model_artifacts(forecaster, processor, metrics)
            
            # Log model with MLflow
            mlflow.tensorflow.log_model(
                forecaster.model,
                "demand_forecasting_model",
                registered_model_name="DemandForecaster"
            )
            
            logger.info("Training pipeline completed successfully!")
            
            return {
                'metrics': metrics,
                'cycle_time_improvement': cycle_time_improvement,
                'model_artifacts': model_artifacts
            }
    
    def _create_evaluation_plots(self, 
                               y_true: np.ndarray, 
                               y_pred: np.ndarray, 
                               forecaster: DemandForecaster,
                               cycle_time_improvement: float):
        """
        Create evaluation plots and save them.
        """
        logger.info("Creating evaluation plots...")
        
        # Create plots directory
        plots_dir = os.path.join(self.model_path, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        
        # Plot 1: Predictions vs Actual
        plt.figure(figsize=(15, 8))
        
        # Show last 100 predictions for clarity
        n_show = min(100, len(y_true))
        x_axis = range(n_show)
        
        plt.subplot(2, 2, 1)
        plt.plot(x_axis, y_true[:n_show], label='Actual Demand', alpha=0.7)
        plt.plot(x_axis, y_pred[:n_show], label='Predicted Demand', alpha=0.7)
        plt.title('Demand Forecasting: Actual vs Predicted')
        plt.xlabel('Time Steps')
        plt.ylabel('Demand')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Residuals
        plt.subplot(2, 2, 2)
        residuals = y_true - y_pred
        plt.scatter(y_pred, residuals, alpha=0.5)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.title('Residuals Plot')
        plt.xlabel('Predicted Demand')
        plt.ylabel('Residuals')
        plt.grid(True, alpha=0.3)
        
        # Plot 3: Distribution of errors
        plt.subplot(2, 2, 3)
        plt.hist(residuals, bins=50, alpha=0.7, edgecolor='black')
        plt.title('Distribution of Prediction Errors')
        plt.xlabel('Prediction Error')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        # Plot 4: Capacity improvement visualization
        plt.subplot(2, 2, 4)
        baseline_error = np.abs(y_true - np.mean(y_true))
        model_error = np.abs(y_true - y_pred)
        
        plt.boxplot([baseline_error, model_error], 
                   labels=['Baseline', 'Neural Network'])
        plt.title(f'Capacity Estimation Accuracy\\n(~{cycle_time_improvement:.1f}% Cycle Time Improvement)')
        plt.ylabel('Absolute Error')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        evaluation_plot_path = os.path.join(plots_dir, 'model_evaluation.png')
        plt.savefig(evaluation_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot training history
        forecaster.plot_training_history(
            save_path=os.path.join(plots_dir, 'training_history.png')
        )
        
        logger.info(f"Evaluation plots saved to {plots_dir}")
    
    def _save_model_artifacts(self, 
                            forecaster: DemandForecaster, 
                            processor: DemandDataProcessor,
                            metrics: Dict) -> Dict:
        """
        Save all model artifacts and metadata.
        """
        logger.info("Saving model artifacts...")
        
        artifacts = {
            'model_path': os.path.join(self.model_path, 'best_model.h5'),
            'scaler_path': os.path.join(self.data_path, 'feature_scaler.joblib'),
            'metadata_path': os.path.join(self.data_path, 'metadata.joblib'),
            'training_timestamp': datetime.now().isoformat(),
            'model_version': '1.0.0',
            'performance_metrics': metrics
        }
        
        # Save artifacts metadata
        artifacts_path = os.path.join(self.model_path, 'model_artifacts.joblib')
        joblib.dump(artifacts, artifacts_path)
        
        # Create model summary
        model_summary = {
            'model_type': 'LSTM Neural Network',
            'use_case': 'Demand Forecasting for Capacity Estimation',
            'features_used': processor.feature_columns,
            'sequence_length': self.sequence_length,
            'performance': metrics,
            'business_impact': {
                'accuracy_improvement_pct': metrics['accuracy_improvement'],
                'cycle_time_reduction_pct': calculate_cycle_time_improvement(
                    metrics['baseline_mae'], 
                    metrics['mae']
                ),
                'use_case_description': 'Optimizes logistics and reduces waste through accurate demand forecasting'
            }
        }
        
        summary_path = os.path.join(self.model_path, 'model_summary.joblib')
        joblib.dump(model_summary, summary_path)
        
        logger.info("Model artifacts saved successfully!")
        return artifacts

def main():
    """
    Main training function.
    """
    trainer = ModelTrainer()
    results = trainer.run_training_pipeline()
    
    print("\\n" + "="*60)
    print("DEMAND FORECASTING MODEL TRAINING COMPLETE")
    print("="*60)
    print(f"Accuracy Improvement: {results['metrics']['accuracy_improvement']:.1f}%")
    print(f"Estimated Cycle Time Reduction: {results['cycle_time_improvement']:.1f}%")
    print(f"Model Performance (MAE): {results['metrics']['mae']:.2f}")
    print(f"Model Performance (MAPE): {results['metrics']['mape']:.2f}%")
    print("="*60)

if __name__ == "__main__":
    main()
