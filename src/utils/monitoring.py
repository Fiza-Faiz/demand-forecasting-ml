"""
Model monitoring and performance tracking for demand forecasting.
Tracks model performance, data drift, and business metrics.
"""

import logging
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metrics import DatasetDriftMetric, DatasetMissingValuesMetric
from evidently.metrics import RegressionQualityMetric
import joblib
import os

logger = logging.getLogger(__name__)

class ModelMonitor:
    """
    Monitor model performance, data drift, and business impact.
    """
    
    def __init__(self, 
                 model_name: str = "demand_forecaster",
                 monitoring_path: str = "monitoring/"):
        self.model_name = model_name
        self.monitoring_path = monitoring_path
        self.performance_log = []
        self.prediction_log = []
        
        os.makedirs(self.monitoring_path, exist_ok=True)
        
        # Setup structured logging
        self.setup_logging()
    
    def setup_logging(self):
        """Setup structured logging for monitoring."""
        log_format = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Performance log handler
        perf_handler = logging.FileHandler(
            os.path.join(self.monitoring_path, 'model_performance.log')
        )
        perf_handler.setFormatter(log_format)
        
        # Prediction log handler
        pred_handler = logging.FileHandler(
            os.path.join(self.monitoring_path, 'predictions.log')
        )
        pred_handler.setFormatter(log_format)
        
        # Add handlers to logger
        self.perf_logger = logging.getLogger(f"{self.model_name}.performance")
        self.perf_logger.addHandler(perf_handler)
        self.perf_logger.setLevel(logging.INFO)
        
        self.pred_logger = logging.getLogger(f"{self.model_name}.predictions")
        self.pred_logger.addHandler(pred_handler)
        self.pred_logger.setLevel(logging.INFO)
    
    def log_prediction(self, 
                      input_features: np.ndarray,
                      prediction: float,
                      confidence_interval: Dict[str, float],
                      processing_time: float,
                      metadata: Optional[Dict] = None):
        """
        Log individual predictions for monitoring.
        """
        prediction_entry = {
            "timestamp": datetime.now().isoformat(),
            "model_name": self.model_name,
            "prediction": float(prediction),
            "confidence_lower": confidence_interval.get("lower", 0),
            "confidence_upper": confidence_interval.get("upper", 0),
            "processing_time_ms": processing_time * 1000,
            "input_shape": list(input_features.shape),
            "metadata": metadata or {}
        }
        
        self.prediction_log.append(prediction_entry)
        self.pred_logger.info(json.dumps(prediction_entry))
    
    def log_performance_metrics(self, 
                              metrics: Dict,
                              data_size: int,
                              model_version: str = "1.0.0"):
        """
        Log model performance metrics.
        """
        performance_entry = {
            "timestamp": datetime.now().isoformat(),
            "model_name": self.model_name,
            "model_version": model_version,
            "data_size": data_size,
            "metrics": metrics,
            "cycle_time_improvement": self.calculate_cycle_time_improvement(metrics)
        }
        
        self.performance_log.append(performance_entry)
        self.perf_logger.info(json.dumps(performance_entry))
    
    def calculate_cycle_time_improvement(self, metrics: Dict) -> float:
        """
        Calculate cycle time improvement from accuracy metrics.
        """
        if 'accuracy_improvement' in metrics:
            # Business rule: 1% accuracy improvement = 0.3% cycle time reduction
            return min(metrics['accuracy_improvement'] * 0.3, 25.0)
        return 0.0
    
    def detect_data_drift(self, 
                         reference_data: pd.DataFrame,
                         current_data: pd.DataFrame,
                         feature_columns: List[str]) -> Dict:
        """
        Detect data drift using Evidently AI.
        """
        logger.info("Running data drift detection...")
        
        try:
            # Setup column mapping
            column_mapping = ColumnMapping()
            column_mapping.numerical_features = feature_columns
            
            # Create drift report
            data_drift_report = Report(metrics=[
                DatasetDriftMetric(),
                DatasetMissingValuesMetric()
            ])
            
            data_drift_report.run(
                reference_data=reference_data[feature_columns], 
                current_data=current_data[feature_columns],
                column_mapping=column_mapping
            )
            
            # Save report
            report_path = os.path.join(
                self.monitoring_path, 
                f"data_drift_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
            )
            data_drift_report.save_html(report_path)
            
            # Extract drift metrics
            drift_result = data_drift_report.as_dict()
            
            drift_summary = {
                "timestamp": datetime.now().isoformat(),
                "drift_detected": drift_result["metrics"][0]["result"]["dataset_drift"],
                "drift_score": drift_result["metrics"][0]["result"].get("drift_score", 0),
                "drifted_features": [
                    feature for feature, drift in 
                    drift_result["metrics"][0]["result"].get("drift_by_columns", {}).items()
                    if drift
                ],
                "report_path": report_path
            }
            
            logger.info(f"Data drift analysis completed. Drift detected: {drift_summary['drift_detected']}")
            
            return drift_summary
            
        except Exception as e:
            logger.error(f"Error in data drift detection: {str(e)}")
            return {"error": str(e)}
    
    def monitor_model_performance(self,
                                y_true: np.ndarray,
                                y_pred: np.ndarray,
                                threshold_degradation: float = 0.1) -> Dict:
        """
        Monitor model performance and detect degradation.
        """
        logger.info("Monitoring model performance...")
        
        # Calculate current performance metrics
        current_metrics = {
            "mae": float(np.mean(np.abs(y_true - y_pred))),
            "mse": float(np.mean((y_true - y_pred) ** 2)),
            "mape": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
            "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        }
        
        # Load baseline performance if available
        baseline_path = os.path.join(self.monitoring_path, "baseline_performance.joblib")
        
        if os.path.exists(baseline_path):
            baseline_metrics = joblib.load(baseline_path)
            
            # Check for performance degradation
            mae_degradation = (current_metrics["mae"] - baseline_metrics["mae"]) / baseline_metrics["mae"]
            
            performance_alert = {
                "performance_degradation_detected": mae_degradation > threshold_degradation,
                "mae_change_percent": mae_degradation * 100,
                "current_mae": current_metrics["mae"],
                "baseline_mae": baseline_metrics["mae"],
                "recommendation": "Retrain model" if mae_degradation > threshold_degradation else "Continue monitoring"
            }
        else:
            # Save current metrics as baseline
            joblib.dump(current_metrics, baseline_path)
            performance_alert = {
                "performance_degradation_detected": False,
                "message": "Baseline performance established"
            }
        
        # Log performance
        self.log_performance_metrics(current_metrics, len(y_true))
        
        monitoring_result = {
            "timestamp": datetime.now().isoformat(),
            "current_performance": current_metrics,
            "performance_alert": performance_alert,
            "sample_size": len(y_true)
        }
        
        # Save monitoring result
        monitoring_file = os.path.join(
            self.monitoring_path,
            f"performance_monitoring_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        
        with open(monitoring_file, 'w') as f:
            json.dump(monitoring_result, f, indent=2)
        
        return monitoring_result
    
    def generate_business_impact_report(self, 
                                      prediction_accuracy: float,
                                      baseline_accuracy: float,
                                      cost_per_unit: float = 10.0) -> Dict:
        """
        Generate business impact report showing cycle time improvement.
        """
        logger.info("Generating business impact report...")
        
        # Calculate accuracy improvement
        accuracy_improvement = ((baseline_accuracy - prediction_accuracy) / baseline_accuracy) * 100
        
        # Calculate cycle time improvement (business rule)
        cycle_time_improvement = min(accuracy_improvement * 0.3, 25.0)
        
        # Estimate cost savings
        daily_cost_reduction = cost_per_unit * (accuracy_improvement / 100) * 1000  # Assume 1000 units/day
        annual_savings = daily_cost_reduction * 365
        
        business_impact = {
            "timestamp": datetime.now().isoformat(),
            "model_performance": {
                "current_mae": prediction_accuracy,
                "baseline_mae": baseline_accuracy,
                "accuracy_improvement_percent": accuracy_improvement
            },
            "business_impact": {
                "cycle_time_reduction_percent": cycle_time_improvement,
                "estimated_daily_cost_reduction": daily_cost_reduction,
                "estimated_annual_savings": annual_savings,
                "capacity_optimization": "Reduced waste through accurate demand prediction",
                "logistics_improvement": "Optimized supply chain planning"
            },
            "recommendations": {
                "continue_monitoring": True,
                "retrain_frequency": "Monthly",
                "performance_threshold": baseline_accuracy * 1.1
            }
        }
        
        # Save business impact report
        report_path = os.path.join(
            self.monitoring_path,
            f"business_impact_report_{datetime.now().strftime('%Y%m%d')}.json"
        )
        
        with open(report_path, 'w') as f:
            json.dump(business_impact, f, indent=2)
        
        logger.info(f"Business impact report saved to {report_path}")
        logger.info(f"Estimated cycle time improvement: {cycle_time_improvement:.1f}%")
        
        return business_impact
    
    def get_recent_performance(self, days: int = 7) -> Dict:
        """
        Get performance metrics for the last N days.
        """
        cutoff_date = datetime.now() - timedelta(days=days)
        
        recent_performance = [
            entry for entry in self.performance_log
            if datetime.fromisoformat(entry["timestamp"]) > cutoff_date
        ]
        
        if not recent_performance:
            return {"message": "No recent performance data available"}
        
        # Calculate average metrics
        avg_metrics = {}
        for metric in ["mae", "mse", "mape", "rmse"]:
            values = [entry["metrics"][metric] for entry in recent_performance if metric in entry["metrics"]]
            if values:
                avg_metrics[f"avg_{metric}"] = np.mean(values)
                avg_metrics[f"std_{metric}"] = np.std(values)
        
        return {
            "period_days": days,
            "num_evaluations": len(recent_performance),
            "average_metrics": avg_metrics,
            "trend": "stable"  # Could implement trend analysis here
        }

class APIMonitor:
    """
    Monitor API performance and usage patterns.
    """
    
    def __init__(self, log_path: str = "monitoring/api_logs/"):
        self.log_path = log_path
        os.makedirs(self.log_path, exist_ok=True)
        
        # Setup API logging
        self.api_logger = logging.getLogger("api_monitor")
        handler = logging.FileHandler(os.path.join(self.log_path, "api_usage.log"))
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        self.api_logger.addHandler(handler)
        self.api_logger.setLevel(logging.INFO)
    
    def log_api_request(self, 
                       endpoint: str,
                       processing_time: float,
                       status_code: int,
                       error_message: Optional[str] = None):
        """
        Log API request details.
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "endpoint": endpoint,
            "processing_time_ms": processing_time * 1000,
            "status_code": status_code,
            "error_message": error_message
        }
        
        self.api_logger.info(json.dumps(log_entry))
    
    def get_api_metrics(self, hours: int = 24) -> Dict:
        """
        Get API usage metrics for the last N hours.
        """
        # In a real implementation, this would parse the log files
        # For now, return mock metrics
        return {
            "total_requests": 1250,
            "avg_response_time_ms": 45.6,
            "error_rate_percent": 0.8,
            "endpoints_usage": {
                "/predict": 800,
                "/forecast": 300,
                "/capacity/optimize": 150
            },
            "period_hours": hours
        }

# Decorator for monitoring API endpoints
def monitor_endpoint(monitor: APIMonitor, endpoint_name: str):
    """
    Decorator to monitor API endpoint performance.
    """
    def decorator(func):
        async def wrapper(*args, **kwargs):
            start_time = time.time()
            error_message = None
            status_code = 200
            
            try:
                result = await func(*args, **kwargs)
                return result
            except Exception as e:
                status_code = 500
                error_message = str(e)
                raise
            finally:
                processing_time = time.time() - start_time
                monitor.log_api_request(
                    endpoint_name,
                    processing_time,
                    status_code,
                    error_message
                )
        
        return wrapper
    return decorator

# Global monitoring instances
model_monitor = ModelMonitor()
api_monitor = APIMonitor()

if __name__ == "__main__":
    # Example usage
    monitor = ModelMonitor()
    
    # Simulate performance monitoring
    y_true = np.random.normal(1000, 100, 100)
    y_pred = y_true + np.random.normal(0, 50, 100)
    
    performance_result = monitor.monitor_model_performance(y_true, y_pred)
    print("Performance monitoring result:", performance_result)
    
    # Generate business impact report
    impact_report = monitor.generate_business_impact_report(
        prediction_accuracy=50.0,
        baseline_accuracy=75.0
    )
    print("Business impact:", impact_report)
