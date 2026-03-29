"""Statistical analysis module for log anomaly detection."""

from __future__ import annotations

from typing import Any

import numpy as np


def calculate_zscore(value: float, values: list[float] | np.ndarray, mean: float | None = None, std: float | None = None) -> float:
    """Calculate the Z-score for a value.
    
    Args:
        value: The value to calculate Z-score for
        values: List of values to calculate mean and std from
        mean: Optional explicit mean (if not provided, calculated from values)
        std: Optional explicit std (if not provided, calculated from values)
    
    Returns:
        The Z-score of the value
    """
    if mean is None:
        if len(values) == 0:
            return 0.0
        mean = np.mean(values)
    
    if std is None:
        if len(values) == 0:
            return 0.0
        std = np.std(values)
    
    if std == 0:
        return 0.0
    
    return (value - mean) / std


def is_outlier_zscore(value: float, values: list[float] | np.ndarray, threshold: float = 3.0) -> bool:
    """Check if a value is an outlier using Z-score method.
    
    Args:
        value: The value to check
        values: List of values to calculate baseline from
        threshold: Number of standard deviations (default 3.0)
    
    Returns:
        True if value is an outlier (beyond threshold std deviations)
    """
    zscore = abs(calculate_zscore(value, values))
    return zscore > threshold


def calculate_iqr_bounds(values: list[float] | np.ndarray, multiplier: float = 1.5) -> tuple[float, float]:
    """Calculate IQR-based lower and upper bounds.
    
    Args:
        values: List of values to calculate IQR from
        multiplier: IQR multiplier (default 1.5)
    
    Returns:
        Tuple of (lower_bound, upper_bound)
    """
    if len(values) < 4:
        return (min(values) if values else 0, max(values) if values else 0)
    
    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    iqr = q3 - q1
    
    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr
    
    return (lower_bound, upper_bound)


def is_outlier_iqr(value: float, values: list[float] | np.ndarray, multiplier: float = 1.5) -> bool:
    """Check if a value is an outlier using IQR method.
    
    Args:
        value: The value to check
        values: List of values to calculate IQR from
        multiplier: IQR multiplier (default 1.5)
    
    Returns:
        True if value is outside IQR bounds
    """
    lower, upper = calculate_iqr_bounds(values, multiplier)
    return value < lower or value > upper


def calculate_rolling_error_frequency(
    entries: list[dict[str, Any]],
    window_seconds: float = 60.0,
    level_key: str = "level",
    timestamp_key: str = "timestamp",
) -> float:
    """Calculate rolling frequency of errors per time window.
    
    Args:
        entries: List of log entries with level and timestamp
        window_seconds: Time window in seconds
        level_key: Key for log level in entries
        timestamp_key: Key for timestamp in entries
    
    Returns:
        Number of errors per time window
    """
    if not entries:
        return 0.0
    
    error_levels = {"ERROR", "FATAL", "CRITICAL", "WARN", "WARNING"}
    
    # Filter to only error entries with valid timestamps
    error_entries = [
        e for e in entries
        if e.get(level_key, "").upper() in error_levels
        and timestamp_key in e
    ]
    
    if not error_entries:
        return 0.0
    
    # Get timestamps
    timestamps = [e[timestamp_key] for e in error_entries]
    
    # Handle different timestamp formats
    if isinstance(timestamps[0], (int, float)):
        # Already numeric (seconds)
        min_ts = min(timestamps)
        max_ts = max(timestamps)
        time_span = max_ts - min_ts if max_ts > min_ts else 1.0
    else:
        # Assume datetime objects
        try:
            from datetime import datetime as dt
            if isinstance(timestamps[0], dt):
                min_ts = min(timestamps)
                max_ts = max(timestamps)
                time_span = (max_ts - min_ts).total_seconds()
                if time_span <= 0:
                    time_span = 1.0
            else:
                time_span = window_seconds
        except Exception:
            time_span = window_seconds
    
    # Calculate frequency
    effective_window = min(window_seconds, time_span)
    if effective_window <= 0:
        effective_window = 1.0
    
    frequency = len(error_entries) * window_seconds / effective_window
    
    return frequency


def detect_anomalies_numeric(
    values: list[float],
    method: str = "zscore",
    threshold: float = 3.0,
    iqr_multiplier: float = 1.5,
) -> list[bool]:
    """Detect anomalies in numeric values.
    
    Args:
        values: List of numeric values
        method: Detection method ('zscore', 'iqr', or 'both')
        threshold: Z-score threshold (default 3.0)
        iqr_multiplier: IQR multiplier (default 1.5)
    
    Returns:
        List of boolean values indicating if each value is an anomaly
    """
    if not values:
        return []
    
    arr = np.array(values)
    results = []
    
    if method in ("zscore", "both"):
        zscore_outliers = [is_outlier_zscore(v, arr, threshold) for v in values]
    
    if method in ("iqr", "both"):
        iqr_outliers = [is_outlier_iqr(v, arr, iqr_multiplier) for v in values]
    
    if method == "both":
        # OR logic: anomaly if detected by either method
        results = [z or i for z, i in zip(zscore_outliers, iqr_outliers)]
    elif method == "zscore":
        results = zscore_outliers
    else:
        results = iqr_outliers
    
    return results
