"""ML-based anomaly detection using IsolationForest."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest


class AnomalyDetector:
    """Anomaly detector using IsolationForest.
    
    This class wraps scikit-learn's IsolationForest to detect anomalies
    in log data based on numeric features like response time, log length, etc.
    """

    def __init__(self, contamination: float = 0.1, n_estimators: int = 100, random_state: int = 42) -> None:
        """Initialize the anomaly detector.
        
        Args:
            contamination: Expected proportion of anomalies in data (0.0 to 0.5)
            n_estimators: Number of isolation trees
            random_state: Random seed for reproducibility
        """
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        self._model: IsolationForest | None = None
        self._is_fitted = False

    def fit(self, features: np.ndarray) -> "AnomalyDetector":
        """Fit the IsolationForest model on training data.
        
        Args:
            features: 2D numpy array of shape (n_samples, n_features)
        
        Returns:
            Self for method chaining
        """
        if len(features) < 10:
            self._is_fitted = False
            return self
        
        self._model = IsolationForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self._model.fit(features)
        self._is_fitted = True
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict anomalies for feature vectors.
        
        Args:
            features: 2D numpy array of shape (n_samples, n_features)
        
        Returns:
            Array of -1 for anomalies, 1 for normal
        """
        if not self._is_fitted or self._model is None:
            return np.ones(len(features))
        
        return self._model.predict(features)

    def predict_anomaly(self, features: np.ndarray) -> np.ndarray:
        """Predict anomalies, returning boolean array.
        
        Args:
            features: 2D numpy array of shape (n_samples, n_features)
        
        Returns:
            Boolean array where True indicates anomaly
        """
        predictions = self.predict(features)
        return predictions == -1

    def score_samples(self, features: np.ndarray) -> np.ndarray:
        """Get anomaly scores for samples.
        
        Lower scores indicate more anomalous.
        
        Args:
            features: 2D numpy array of shape (n_samples, n_features)
        
        Returns:
            Array of anomaly scores
        """
        if not self._is_fitted or self._model is None:
            return np.zeros(len(features))
        
        return self._model.score_samples(features)

    @property
    def is_fitted(self) -> bool:
        """Check if model has been fitted."""
        return self._is_fitted


def create_features_from_logs(logs: list[dict[str, Any]]) -> np.ndarray:
    """Create numeric feature matrix from log entries.
    
    Args:
        logs: List of log entry dictionaries
    
    Returns:
        2D numpy array of features
    """
    features: list[list[float]] = []
    
    for log in logs:
        feature_vector: list[float] = []
        
        # Numeric fields
        response_time = log.get("response_time", log.get("duration", log.get("latency", 0)))
        if isinstance(response_time, (int, float)):
            feature_vector.append(float(response_time))
        else:
            feature_vector.append(0.0)
        
        # Log length
        message = log.get("message", log.get("raw", ""))
        feature_vector.append(float(len(message)))
        
        # Has error keywords
        level = log.get("level", "INFO").upper()
        has_error = 1.0 if level in ("ERROR", "FATAL", "CRITICAL", "WARN", "WARNING") else 0.0
        feature_vector.append(has_error)
        
        # Timestamp-based features (if available)
        timestamp = log.get("timestamp")
        if timestamp:
            if isinstance(timestamp, (int, float)):
                # Use as-is for numerical processing
                feature_vector.append(float(timestamp) % 86400)  # Time of day in seconds
            else:
                feature_vector.append(0.0)
        else:
            feature_vector.append(0.0)
        
        features.append(feature_vector)
    
    return np.array(features)


def detect_anomalies_with_ml(
    logs: list[dict[str, Any]],
    contamination: float = 0.1,
) -> list[dict[str, Any]]:
    """Detect anomalies in log entries using ML.
    
    Args:
        logs: List of log entry dictionaries
        contamination: Expected proportion of anomalies
    
    Returns:
        List of log entries marked as anomalies
    """
    if len(logs) < 3:
        return []
    
    features = create_features_from_logs(logs)
    
    # Extract response times for hard threshold check
    response_times = features[:, 0] if features.size > 0 else np.array([])
    
    # Calculate hard threshold (10x median)
    hard_threshold_anomalies = detect_hard_threshold_anomalies(response_times)
    
    # Only run ML if we have enough data
    if len(logs) >= 10:
        detector = AnomalyDetector(contamination=contamination)
        detector.fit(features)
        
        ml_anomaly_mask = detector.predict_anomaly(features)
        scores = detector.score_samples(features)
    else:
        ml_anomaly_mask = np.zeros(len(logs), dtype=bool)
        scores = np.zeros(len(logs))
    
    # Combine: use ML results OR hard threshold (OR logic)
    combined_anomaly_mask = ml_anomaly_mask | hard_threshold_anomalies
    
    results: list[dict[str, Any]] = []
    for i, (log, is_anomaly) in enumerate(zip(logs, combined_anomaly_mask)):
        if is_anomaly:
            result = log.copy()
            result["anomaly_score"] = float(scores[i]) if i < len(scores) else -1.0
            
            # Mark which method detected it
            if hard_threshold_anomalies[i]:
                result["anomaly_method"] = "hard_threshold"
            else:
                result["anomaly_method"] = "isolation_forest"
            
            results.append(result)
    
    return results


def detect_hard_threshold_anomalies(values: np.ndarray, threshold_multiplier: float = 10.0) -> np.ndarray:
    """Detect anomalies using hard threshold: values > 10x median are always flagged.
    
    Args:
        values: 1D numpy array of numeric values
        threshold_multiplier: Multiplier for median (default 10x)
    
    Returns:
        Boolean array where True indicates anomaly
    """
    if len(values) < 3:
        return np.zeros(len(values), dtype=bool)
    
    median = np.median(values)
    
    # Avoid division by zero
    if median == 0:
        return np.zeros(len(values), dtype=bool)
    
    threshold = median * threshold_multiplier
    
    # Flag values above threshold
    hard_anomalies = values > threshold
    
    return hard_anomalies
