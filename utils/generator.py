#!/usr/bin/env python3
"""Generate fake log data for testing LogLens."""

from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timedelta


LEVELS = ["DEBUG", "INFO", "INFO", "INFO", "WARN", "ERROR"]

SERVICES = ["api-gateway", "auth-service", "payment-service", "user-service", "notification-service"]

ERROR_MESSAGES = [
    "Connection timeout",
    "Database connection failed",
    "Memory limit exceeded",
    "Invalid request format",
    "Authentication failed",
    "Rate limit exceeded",
    "Service unavailable",
    "Disk space critical",
]

NORMAL_MESSAGES = [
    "Request processed successfully",
    "User logged in",
    "Cache updated",
    "Job completed",
    "Health check passed",
    "Data synced",
    "Session created",
]


def generate_log_entry(timestamp: datetime, inject_anomaly: bool = False) -> str:
    """Generate a single log entry."""
    level = random.choice(LEVELS)
    service = random.choice(SERVICES)
    
    if inject_anomaly or level == "ERROR":
        message = random.choice(ERROR_MESSAGES)
    else:
        message = random.choice(NORMAL_MESSAGES)
    
    # Add response time
    if inject_anomaly:
        response_time = random.randint(5000, 20000)  # High response time for anomalies
    else:
        response_time = random.randint(10, 500)  # Normal response time
    
    log_data = {
        "timestamp": timestamp.isoformat() + "Z",
        "level": level,
        "service": service,
        "message": message,
        "response_time": response_time,
        "request_id": f"req_{random.randint(100000, 999999)}",
    }
    
    return json.dumps(log_data)


def generate_plain_log_entry(timestamp: datetime, inject_anomaly: bool = False) -> str:
    """Generate plain text log entry."""
    level = random.choice(LEVELS)
    service = random.choice(SERVICES)
    
    if inject_anomaly or level == "ERROR":
        message = random.choice(ERROR_MESSAGES)
    else:
        message = random.choice(NORMAL_MESSAGES)
    
    if inject_anomaly:
        response_time = random.randint(5000, 20000)
    else:
        response_time = random.randint(10, 500)
    
    ts_str = timestamp.strftime("%Y-%m-%d %H:%M:%S")
    return f"{ts_str} {level:5s} [{service}] {message} - response_time={response_time}ms"


def main() -> None:
    """Generate sample logs."""
    # Determine output mode
    output_format = "plain"
    if len(sys.argv) > 1:
        if sys.argv[1] == "--json":
            output_format = "json"
        elif sys.argv[1] == "--help":
            print("Usage: python generator.py [--json]")
            print("  --json  Output JSON format")
            return
    
    base_time = datetime.now() - timedelta(minutes=60)
    anomaly_indices = set(random.sample(range(1000), 15))
    
    output = []
    for i in range(1000):
        timestamp = base_time + timedelta(seconds=i * 3.6)
        inject_anomaly = i in anomaly_indices
        
        if output_format == "json":
            output.append(generate_log_entry(timestamp, inject_anomaly))
        else:
            output.append(generate_plain_log_entry(timestamp, inject_anomaly))
    
    sys.stdout.write("\n".join(output))


if __name__ == "__main__":
    main()
