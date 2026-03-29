"""Tests for statistics module."""

import pytest
import numpy as np
from core.statistics import (
    calculate_zscore,
    is_outlier_zscore,
    calculate_iqr_bounds,
    is_outlier_iqr,
    calculate_rolling_error_frequency,
)


class TestZScore:
    """Tests for Z-score calculations."""

    def test_calculate_zscore_basic(self) -> None:
        """Test basic Z-score calculation."""
        values = [10, 12, 14, 16, 18]
        result = calculate_zscore(18, values)
        
        # For [10,12,14,16,18], mean=14, std=~2.83, so zscore of 18 = (18-14)/2.83 = ~1.41
        assert result == pytest.approx(1.4142, rel=0.01)

    def test_calculate_zscore_with_mean(self) -> None:
        """Test Z-score with explicit mean and std."""
        result = calculate_zscore(20, values=[], mean=10, std=5)
        
        assert result == 2.0

    def test_is_outlier_zscore_true(self) -> None:
        """Test outlier detection above threshold."""
        values = [10.0, 11.0, 12.0, 10.0, 11.0]
        
        assert bool(is_outlier_zscore(25, values, threshold=3.0)) is True

    def test_is_outlier_zscore_false(self) -> None:
        """Test non-outlier within threshold."""
        values = [10.0, 11.0, 12.0, 10.0, 11.0]
        
        assert bool(is_outlier_zscore(12.5, values, threshold=3.0)) is False

    def test_calculate_zscore_zero_std(self) -> None:
        """Test Z-score when std is zero."""
        values = [5.0, 5.0, 5.0, 5.0]
        
        result = calculate_zscore(5.0, values)
        
        assert result == 0.0


class TestIQR:
    """Tests for IQR-based outlier detection."""

    def test_calculate_iqr_bounds(self) -> None:
        """Test IQR bounds calculation."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        
        lower, upper = calculate_iqr_bounds(values)
        
        assert lower < 3.5  # Should be less than Q1
        assert upper > 7.5  # Should be greater than Q3

    def test_is_outlier_iqr_below_lower(self) -> None:
        """Test outlier below lower bound."""
        values = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
        
        assert bool(is_outlier_iqr(1.0, values)) is True

    def test_is_outlier_iqr_above_upper(self) -> None:
        """Test outlier above upper bound."""
        values = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
        
        assert bool(is_outlier_iqr(100.0, values)) is True

    def test_is_outlier_iqr_within_bounds(self) -> None:
        """Test non-outlier within IQR bounds."""
        values = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
        
        assert bool(is_outlier_iqr(12.0, values)) is False


class TestRollingFrequency:
    """Tests for rolling error frequency."""

    def test_calculate_rolling_error_frequency(self) -> None:
        """Test basic rolling frequency calculation."""
        # Simulate log entries with timestamps and levels
        entries = [
            {"timestamp": 0, "level": "ERROR"},
            {"timestamp": 10, "level": "ERROR"},
            {"timestamp": 20, "level": "INFO"},
            {"timestamp": 30, "level": "ERROR"},
        ]
        
        frequency = calculate_rolling_error_frequency(entries, window_seconds=30)
        
        assert frequency == pytest.approx(3.0, rel=0.1)  # 3 errors in 30 seconds

    def test_calculate_frequency_empty_entries(self) -> None:
        """Test frequency with empty entries."""
        frequency = calculate_rolling_error_frequency([], window_seconds=60)
        
        assert frequency == 0.0

    def test_calculate_frequency_no_errors(self) -> None:
        """Test frequency when no errors present."""
        entries = [
            {"timestamp": 0, "level": "INFO"},
            {"timestamp": 10, "level": "INFO"},
        ]
        
        frequency = calculate_rolling_error_frequency(entries, window_seconds=60)
        
        assert frequency == 0.0
