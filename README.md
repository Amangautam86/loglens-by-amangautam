# LogLens - Log Anomaly Detector
🌐 Live Demo: https://loglens-by-amangautam.onrender.com/

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-green.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**LogLens** is a deployable web application that analyzes log files and instantly highlights statistical anomalies (spikes in errors, unusual latency, strange patterns) using mathematics and machine learning.

## Problem

Developers waste hours digging through thousands of lines of server logs to find the root cause of crashes or spikes.

## Solution

LogLens automatically detects anomalies using:
- **Z-Score**: Statistical method for detecting values beyond N standard deviations
- **IQR (Interquartile Range)**: Robust statistical method for outlier detection  
- **IsolationForest**: Scikit-learn ML algorithm for complex pattern detection

## Features

- 📤 Upload log files (JSON, plain text, syslog)
- 🔍 Multiple detection methods (stats + ML)
- 📈 Interactive timeline visualization
- 🎛️ Adjustable sensitivity threshold
- 🚀 Deployable to Render

## Quick Start

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run ui/app.py
```

### Generate Test Data

```bash
# Generate sample logs (plain text)
python utils/generator.py > sample.log

# Generate JSON logs
python utils/generator.py --json > sample.json

# Then upload sample.log to the web app
```

### Docker Deployment

```bash
# Build the image
docker build -t loglens .

# Run locally
docker run -p 8501:8501 loglens
```

## Deployment to Render

1. Push your code to GitHub
2. Create a new Web Service on [Render](https://render.com)
3. Configure:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `streamlit run ui/app.py --server.port=$PORT --server.address=0.0.0.0`
4. Set environment variable: `PORT=8501`

**Render Start Command** (use exactly this):
```
streamlit run ui/app.py --server.port=$PORT --server.address=0.0.0.0
```

## Project Structure

```
loglens/
├── core/           # Core detection algorithms
│   ├── parser.py       # Log format parsers
│   ├── statistics.py    # Z-score, IQR, rolling window
│   └── ml_detector.py  # IsolationForest wrapper
├── ui/
│   └── app.py      # Streamlit frontend
├── utils/
│   └── generator.py    # Fake log generator
├── tests/          # Unit tests
├── requirements.txt
├── Dockerfile
└── README.md
```

## Supported Log Formats

### JSON
```json
{"timestamp": "2024-01-15T10:00:00Z", "level": "ERROR", "message": "Connection failed", "response_time": 150}
```

### Plain Text
```
2024-01-15 10:00:00 ERROR Database connection failed - response_time=150ms
```

### Syslog
```
Jan 15 10:00:00 server sshd[1234]: ERROR: Connection refused
```

## How It Works

1. **Parser**: Auto-detects log format and extracts timestamp, level, message, numeric fields
2. **Statistical Analysis**: Calculates baseline using Z-Score and IQR methods
3. **ML Detection**: Uses IsolationForest for complex multi-dimensional anomaly detection
4. **Visualization**: Displays results in interactive Plotly charts

## API Reference

### Python API

```python
from core.parser import LogParser
from core.statistics import detect_anomalies_numeric
from core.ml_detector import detect_anomalies_with_ml

# Parse logs
parser = LogParser()
logs = parser.parse_file("sample.log")

# Detect anomalies (stats)
anomalies = detect_anomalies_numeric(values, method="zscore")

# Detect anomalies (ML)
ml_anomalies = detect_anomalies_with_ml(logs, contamination=0.1)
```

## Screenshots

![LogLens Dashboard](screenshot.png)

## Tech Stack

- **Backend**: Python 3.11, Pandas, NumPy, Scikit-Learn
- **ML**: IsolationForest (scikit-learn)
- **Frontend**: Streamlit
- **Visualization**: Plotly
- **Deployment**: Docker, Render

## License

MIT License
