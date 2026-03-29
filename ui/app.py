"""LogLens - Streamlit UI for Log Anomaly Detection."""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import io
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.parser import LogParser, ParsedLogEntry
from core.statistics import (
    calculate_rolling_error_frequency,
    detect_anomalies_numeric,
)
from core.ml_detector import create_features_from_logs, detect_anomalies_with_ml


def parse_log_file(uploaded_file: Any) -> list[dict[str, Any]]:
    """Parse uploaded log file into list of dicts."""
    parser = LogParser()
    logs: list[dict[str, Any]] = []
    
    # Read file content
    content = uploaded_file.getvalue().decode("utf-8", errors="replace")
    lines = content.split("\n")
    
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        
        parsed = parser.parse(line)
        if parsed:
            log_entry: dict[str, Any] = {
                "line_number": i + 1,
                "timestamp": parsed.timestamp,
                "level": parsed.level,
                "message": parsed.message,
                "raw": parsed.raw,
            }
            # Add numeric fields
            for key, value in parsed.numeric_fields.items():
                log_entry[key] = value
            
            # Also try to extract response_time from common keys
            if "duration" in parsed.numeric_fields:
                log_entry["response_time"] = parsed.numeric_fields["duration"]
            elif "latency" in parsed.numeric_fields:
                log_entry["response_time"] = parsed.numeric_fields["latency"]
            
            logs.append(log_entry)
    
    return logs


def detect_all_anomalies(
    logs: list[dict[str, Any]],
    method: str = "both",
    sensitivity: float = 0.1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Detect anomalies using all methods.
    
    Returns:
        Tuple of (zscore/iqr anomalies, ml anomalies)
    """
    # Prepare numeric values
    response_times = [
        log.get("response_time", log.get("duration", 0))
        for log in logs
    ]
    
    # Filter to valid numeric values
    valid_times = [(i, t) for i, t in enumerate(response_times) if t > 0]
    
    if valid_times and method in ("zscore", "iqr", "both"):
        values = [t for _, t in valid_times]
        indices = [i for i, _ in valid_times]
        
        outliers = detect_anomalies_numeric(values, method=method, threshold=3.0 - (1 - sensitivity))
        
        zscore_anomalies: list[dict[str, Any]] = []
        for idx, is_outlier in zip(indices, outliers):
            if is_outlier:
                zscore_anomalies.append(logs[idx])
    else:
        zscore_anomalies = []
    
    # ML-based detection
    if method in ("ml", "both"):
        ml_anomalies = detect_anomalies_with_ml(logs, contamination=sensitivity)
    else:
        ml_anomalies = []
    
    return zscore_anomalies, ml_anomalies


def create_timeline_chart(logs: list[dict[str, Any]], anomalies: list[dict[str, Any]]) -> go.Figure:
    """Create timeline chart showing anomalies."""
    df = pd.DataFrame(logs)
    
    if df.empty or "timestamp" not in df.columns:
        # Create dummy chart
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(range(len(logs))), y=[0]*len(logs), mode="lines", name="Logs"))
        return fig
    
    # Convert timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    
    # Create anomaly set for quick lookup
    anomaly_lines = {a.get("line_number") for a in anomalies}
    df["is_anomaly"] = df["line_number"].isin(anomaly_lines)
    
    # Create color column
    df["color"] = df.apply(
        lambda x: "red" if x.get("level") in ("ERROR", "FATAL", "CRITICAL")
        else "yellow" if x.get("level") in ("WARN", "WARNING")
        else "blue",
        axis=1
    )
    df["anomaly_color"] = df.apply(
        lambda x: "red" if x["is_anomaly"] else x["color"],
        axis=1
    )
    
    fig = px.scatter(
        df,
        x="timestamp",
        y="response_time" if "response_time" in df.columns else None,
        color="anomaly_color",
        hover_data=["level", "message"],
        title="Log Timeline with Anomalies",
    )
    
    fig.update_traces(marker=dict(size=8))
    fig.update_layout(
        xaxis_title="Timestamp",
        yaxis_title="Response Time (ms)" if "response_time" in df.columns else "Log Index",
        showlegend=False,
    )
    
    return fig


def main() -> None:
    """Main Streamlit app."""
    st.set_page_config(
        page_title="LogLens - Log Anomaly Detector",
        page_icon="🔍",
        layout="wide",
    )
    
    st.title("🔍 LogLens: Real-Time Log Anomaly Detector")
    st.markdown("Upload your log files to instantly detect statistical anomalies and ML-based patterns.")
    
    # Sidebar
    st.sidebar.header("Configuration")
    
    uploaded_file = st.sidebar.file_uploader(
        "Upload Log File",
        type=["log", "txt", "csv", "json"],
    )
    
    sensitivity = st.sidebar.slider(
        "Sensitivity (Anomaly Threshold)",
        min_value=0.01,
        max_value=0.5,
        value=0.1,
        step=0.01,
        help="Lower = more strict, Higher = more lenient",
    )
    
    detection_method = st.sidebar.selectbox(
        "Detection Method",
        ["both", "zscore", "iqr", "ml"],
        help="Z-Score/IQR for stats, ML for IsolationForest",
    )
    
    if uploaded_file is None:
        st.info("👆 Please upload a log file to get started.")
        
        # Show sample format
        st.markdown("### Supported Formats")
        st.code("""
# JSON logs
{"timestamp": "2024-01-15T10:00:00Z", "level": "ERROR", "message": "Connection failed", "response_time": 150}

# Plain text
2024-01-15 10:00:00 ERROR Database connection failed

# Syslog
Jan 15 10:00:00 server sshd[1234]: ERROR: Connection refused
        """, language="text")
        return
    
    # Parse logs
    with st.spinner("Parsing log file..."):
        logs = parse_log_file(uploaded_file)
    
    if not logs:
        st.error("No valid log entries found in the file.")
        return
    
    st.success(f"Parsed {len(logs)} log entries!")
    
    # Detect anomalies
    with st.spinner("Detecting anomalies..."):
        zscore_anomalies, ml_anomalies = detect_all_anomalies(
            logs,
            method=detection_method,
            sensitivity=sensitivity,
        )
    
    # Combine and dedupe anomalies
    all_anomalies = zscore_anomalies + ml_anomalies
    seen_lines = set()
    unique_anomalies = []
    for a in all_anomalies:
        line_num = a.get("line_number")
        if line_num not in seen_lines:
            seen_lines.add(line_num)
            unique_anomalies.append(a)
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    error_count = sum(1 for log in logs if log.get("level") in ("ERROR", "FATAL", "CRITICAL"))
    warn_count = sum(1 for log in logs if log.get("level") in ("WARN", "WARNING"))
    
    with col1:
        st.metric("Total Lines", len(logs))
    with col2:
        st.metric("Anomalies Found", len(unique_anomalies), delta_color="inverse")
    with col3:
        error_rate = (error_count / len(logs) * 100) if logs else 0
        st.metric("Error Rate", f"{error_rate:.1f}%")
    with col4:
        st.metric("Warnings", warn_count)
    
    # Timeline chart
    st.subheader("📈 Anomaly Timeline")
    fig = create_timeline_chart(logs, unique_anomalies)
    st.plotly_chart(fig, use_container_width=True)
    
    # Anomaly details
    if unique_anomalies:
        st.subheader(f"🚨 Detected Anomalies ({len(unique_anomalies)})")
        
        # Convert to dataframe for display
        anomaly_df = pd.DataFrame(unique_anomalies)
        
        # Filter columns
        display_cols = ["line_number", "level", "message"]
        if "anomaly_score" in anomaly_df.columns:
            display_cols.append("anomaly_score")
        
        available_cols = [c for c in display_cols if c in anomaly_df.columns]
        
        st.dataframe(
            anomaly_df[available_cols],
            use_container_width=True,
            height=300,
        )
        
        # Raw anomaly data expander
        with st.expander("View Raw Anomaly Data"):
            st.json(unique_anomalies[:5])
    else:
        st.info("No anomalies detected with current settings.")
    
    # Log level distribution
    st.subheader("📊 Log Level Distribution")
    level_counts = pd.Series([log.get("level", "UNKNOWN") for log in logs]).value_counts()
    fig2 = px.pie(
        values=level_counts.values,
        names=level_counts.index,
        title="Log Levels",
    )
    st.plotly_chart(fig2, use_container_width=True)


if __name__ == "__main__":
    main()
