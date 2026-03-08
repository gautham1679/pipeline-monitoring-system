# ⚡ AI Data Pipeline Monitoring System

> A fully local, open-source system that monitors ETL pipelines,
> detects anomalies with Machine Learning, and visualises pipeline
> health in a real-time Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.5-orange)
![SQLite](https://img.shields.io/badge/Database-SQLite-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 🏗️ Architecture

ETL Pipeline → Metrics Logger → SQLite DB → Isolation Forest → Dashboard

## ✨ Features

- Simulated ETL pipeline with realistic dirty data
- SQLite metrics database (13 columns per run)
- Isolation Forest anomaly detection (unsupervised ML)
- Streamlit dashboard with Plotly charts
- One-click pipeline runs and anomaly detection from UI

## 🚀 Quick Start
```bash
# Clone the repo
git clone https://github.com/YOUR-USERNAME/pipeline-monitoring-system.git
cd pipeline-monitoring-system

# Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1   # Windows
source venv/bin/activate       # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Seed data and launch
python pipeline/etl_pipeline.py 30
python ml/anomaly_detection.py
streamlit run dashboard/app.py
```

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python + Pandas | ETL pipeline & data cleaning |
| Scikit-learn | Isolation Forest anomaly detection |
| SQLite | Metrics storage |
| Streamlit | Monitoring dashboard |
| Plotly | Interactive charts |
| Faker | Realistic data simulation |

## 📁 Project Structure
```
pipeline-monitoring-system/
├── pipeline/etl_pipeline.py       # ETL simulation
├── monitoring/metrics_logger.py   # SQLite logging
├── ml/anomaly_detection.py        # Isolation Forest
├── dashboard/app.py               # Streamlit UI
├── database/                      # Auto-generated DB
└── requirements.txt
```
