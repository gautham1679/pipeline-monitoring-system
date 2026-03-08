# pipeline/etl_pipeline.py

import pandas as pd
import numpy as np
import time
import random
import sys
import os
from faker import Faker
from datetime import datetime

# Allow imports from project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from monitoring.metrics_logger import MetricsLogger

fake = Faker()


# ──────────────────────────────────────────────
# STAGE 1: EXTRACT
# ──────────────────────────────────────────────
def extract() -> pd.DataFrame:
    """Simulate extracting raw data from a source system."""
    print("[EXTRACT] Generating raw data...")

    num_records = random.randint(800, 1200)  # Vary record count each run

    data = {
        "id":         [fake.uuid4() for _ in range(num_records)],
        "name":       [fake.name() for _ in range(num_records)],
        "email":      [fake.email() for _ in range(num_records)],
        "age":        [random.choice([random.randint(18, 80), None]) for _ in range(num_records)],
        "salary":     [random.choice([round(random.uniform(30000, 150000), 2), None]) for _ in range(num_records)],
        "country":    [fake.country() for _ in range(num_records)],
        "signup_date":[fake.date_this_decade() for _ in range(num_records)],
        "is_active":  [random.choice([True, False, None]) for _ in range(num_records)],
    }

    df = pd.DataFrame(data)

    # Inject duplicate rows to simulate dirty data
    duplicate_rows = df.sample(n=random.randint(10, 50))
    df = pd.concat([df, duplicate_rows], ignore_index=True)

    print(f"[EXTRACT] Raw records extracted: {len(df)}")
    return df


# ──────────────────────────────────────────────
# STAGE 2: TRANSFORM
# ──────────────────────────────────────────────
def transform(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean and transform the raw data. Returns cleaned df + quality stats."""
    print("[TRANSFORM] Cleaning and transforming data...")

    initial_count = len(df)
    transform_stats = {}

    # Drop duplicates
    df = df.drop_duplicates()
    transform_stats["duplicates_removed"] = initial_count - len(df)

    # Fill missing values
    df["age"]       = df["age"].fillna(df["age"].median())
    df["salary"]    = df["salary"].fillna(df["salary"].median())
    df["is_active"] = df["is_active"].fillna(False)

    # Standardize columns
    df["name"]    = df["name"].str.strip().str.title()
    df["email"]   = df["email"].str.strip().str.lower()
    df["country"] = df["country"].str.strip().str.upper()

    # Type casting
    df["age"]         = df["age"].astype(int)
    df["signup_date"] = pd.to_datetime(df["signup_date"])

    # Derived column
    df["salary_bracket"] = pd.cut(
        df["salary"],
        bins=[0, 50000, 100000, float("inf")],
        labels=["Low", "Mid", "High"]
    )

    transform_stats["null_values_fixed"] = initial_count - df.isnull().sum().sum()
    transform_stats["final_record_count"] = len(df)

    print(f"[TRANSFORM] Records after cleaning: {len(df)}")
    return df, transform_stats


# ──────────────────────────────────────────────
# STAGE 3: LOAD
# ──────────────────────────────────────────────
def load(df: pd.DataFrame) -> str:
    """Simulate loading data into a destination (CSV as mock data warehouse)."""
    print("[LOAD] Loading data to destination...")

    os.makedirs("data", exist_ok=True)
    output_path = "data/processed_data.csv"
    df.to_csv(output_path, index=False)

    print(f"[LOAD] Data saved to {output_path}")
    return output_path


# ──────────────────────────────────────────────
# MAIN PIPELINE RUNNER
# ──────────────────────────────────────────────
def run_pipeline():
    """Orchestrates Extract → Transform → Load and logs all metrics."""
    print("\n" + "="*50)
    print(f"  PIPELINE RUN — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*50)

    logger = MetricsLogger()
    pipeline_start = time.time()
    error_count = 0
    status = "success"

    try:
        # --- Extract ---
        extract_start = time.time()
        df_raw = extract()
        extract_duration = round(time.time() - extract_start, 3)

        # Simulate occasional slow extract
        time.sleep(random.uniform(0.5, 2.5))

        # --- Transform ---
        transform_start = time.time()
        df_clean, t_stats = transform(df_raw)
        transform_duration = round(time.time() - transform_start, 3)

        time.sleep(random.uniform(0.3, 1.5))

        # --- Load ---
        load_start = time.time()
        output_path = load(df_clean)
        load_duration = round(time.time() - load_start, 3)

        time.sleep(random.uniform(0.2, 1.0))

    except Exception as e:
        print(f"[ERROR] Pipeline failed: {e}")
        error_count += 1
        status = "failed"
        df_clean = pd.DataFrame()
        t_stats = {"duplicates_removed": 0, "null_values_fixed": 0, "final_record_count": 0}
        extract_duration = transform_duration = load_duration = 0

    total_runtime = round(time.time() - pipeline_start, 3)

    # ── Log Metrics ──
    metrics = {
        "timestamp":          datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status":             status,
        "total_runtime_sec":  total_runtime,
        "extract_runtime_sec":extract_duration,
        "transform_runtime_sec": transform_duration,
        "load_runtime_sec":   load_duration,
        "records_extracted":  len(df_raw) if status == "success" else 0,
        "records_loaded":     t_stats.get("final_record_count", 0),
        "duplicates_removed": t_stats.get("duplicates_removed", 0),
        "null_values_fixed":  t_stats.get("null_values_fixed", 0),
        "error_count":        error_count,
    }

    logger.log_metrics(metrics)

    print(f"\n[PIPELINE] ✅ Completed in {total_runtime}s | Status: {status.upper()}")
    print("="*50 + "\n")
    return metrics


# ──────────────────────────────────────────────
# SIMULATE MULTIPLE RUNS (builds historical data)
# ──────────────────────────────────────────────
if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    print(f"Running pipeline {runs} times to build historical metrics...\n")

    for i in range(runs):
        print(f"--- Run {i+1}/{runs} ---")
        run_pipeline()
        time.sleep(0.5)

    print(f"\n✅ All {runs} pipeline runs complete. Metrics stored in database.")


## 🏛️ Architecture of This File
'''
run_pipeline()
    │
    ├── extract()        → Generates fake raw data with nulls & duplicates
    │
    ├── transform()      → Cleans, standardizes, enriches data
    │
    ├── load()           → Saves clean CSV to data/
    │
    └── MetricsLogger()  → Logs all timing + quality metrics to SQLite  '''