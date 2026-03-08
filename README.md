# ⚡ AI Data Pipeline Monitoring System

A local, fully open-source system that simulates an ETL pipeline,
logs metrics to SQLite, detects anomalies with Isolation Forest,
and visualizes pipeline health in a Streamlit dashboard.

## Tech Stack
- Python · Pandas · Scikit-learn · SQLite · Streamlit · Plotly

## Quick Start

# 1. Activate virtual environment
.\venv\Scripts\Activate.ps1

# 2. Generate pipeline data
python pipeline/etl_pipeline.py 30

# 3. Run anomaly detection
python ml/anomaly_detection.py

# 4. Launch dashboard
streamlit run dashboard/app.py

## Project Structure
pipeline-monitoring-system/
├── data/                     # Processed CSV output
├── pipeline/etl_pipeline.py  # ETL simulation
├── monitoring/metrics_logger.py  # SQLite logging
├── ml/anomaly_detection.py   # Isolation Forest
├── dashboard/app.py          # Streamlit UI
├── database/metrics.db       # Auto-generated SQLite DB
└── requirements.txt