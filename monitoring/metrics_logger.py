# monitoring/metrics_logger.py

import sqlite3
import pandas as pd
import os
from datetime import datetime


# ──────────────────────────────────────────────
# DATABASE CONFIGURATION
# ──────────────────────────────────────────────
DB_DIR  = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database")
DB_PATH = os.path.join(DB_DIR, "metrics.db")


class MetricsLogger:
    """
    Handles all SQLite operations for pipeline metrics.
    
    Responsibilities:
    - Create DB schema on first run
    - Insert metrics after each pipeline run
    - Query metrics for ML model and dashboard
    """

    def __init__(self):
        os.makedirs(DB_DIR, exist_ok=True)
        self._create_table()

    # ──────────────────────────────────────────
    # SCHEMA CREATION
    # ──────────────────────────────────────────
    def _create_table(self):
        """Create the pipeline_metrics table if it doesn't exist."""
        query = """
        CREATE TABLE IF NOT EXISTS pipeline_metrics (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp               TEXT    NOT NULL,
            status                  TEXT    NOT NULL,
            total_runtime_sec       REAL,
            extract_runtime_sec     REAL,
            transform_runtime_sec   REAL,
            load_runtime_sec        REAL,
            records_extracted       INTEGER,
            records_loaded          INTEGER,
            duplicates_removed      INTEGER,
            null_values_fixed       INTEGER,
            error_count             INTEGER,
            is_anomaly              INTEGER DEFAULT 0
        );
        """
        with self._get_connection() as conn:
            conn.execute(query)
            conn.commit()

    # ──────────────────────────────────────────
    # CONNECTION HELPER
    # ──────────────────────────────────────────
    def _get_connection(self) -> sqlite3.Connection:
        """Returns a SQLite connection to the metrics database."""
        return sqlite3.connect(DB_PATH)

    # ──────────────────────────────────────────
    # INSERT METRICS
    # ──────────────────────────────────────────
    def log_metrics(self, metrics: dict):
        """
        Insert a single pipeline run's metrics into the database.
        
        Args:
            metrics (dict): Dictionary of metric key-value pairs from ETL run.
        """
        query = """
        INSERT INTO pipeline_metrics (
            timestamp,
            status,
            total_runtime_sec,
            extract_runtime_sec,
            transform_runtime_sec,
            load_runtime_sec,
            records_extracted,
            records_loaded,
            duplicates_removed,
            null_values_fixed,
            error_count
        ) VALUES (
            :timestamp,
            :status,
            :total_runtime_sec,
            :extract_runtime_sec,
            :transform_runtime_sec,
            :load_runtime_sec,
            :records_extracted,
            :records_loaded,
            :duplicates_removed,
            :null_values_fixed,
            :error_count
        );
        """
        with self._get_connection() as conn:
            conn.execute(query, metrics)
            conn.commit()

        print(f"[METRICS] ✅ Logged run at {metrics['timestamp']} → "
              f"Runtime: {metrics['total_runtime_sec']}s | "
              f"Records: {metrics['records_loaded']} | "
              f"Status: {metrics['status'].upper()}")

    # ──────────────────────────────────────────
    # FETCH ALL METRICS
    # ──────────────────────────────────────────
    def get_all_metrics(self) -> pd.DataFrame:
        """
        Fetch all pipeline run metrics as a DataFrame.
        
        Returns:
            pd.DataFrame: All rows from pipeline_metrics table.
        """
        query = "SELECT * FROM pipeline_metrics ORDER BY id ASC;"
        with self._get_connection() as conn:
            df = pd.read_sql_query(query, conn)

        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])

        return df

    # ──────────────────────────────────────────
    # FETCH RECENT METRICS
    # ──────────────────────────────────────────
    def get_recent_metrics(self, n: int = 50) -> pd.DataFrame:
        """
        Fetch the most recent N pipeline runs.
        
        Args:
            n (int): Number of recent runs to retrieve.
            
        Returns:
            pd.DataFrame: Last N rows from pipeline_metrics.
        """
        query = f"""
        SELECT * FROM pipeline_metrics 
        ORDER BY id DESC 
        LIMIT {n};
        """
        with self._get_connection() as conn:
            df = pd.read_sql_query(query, conn)

        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.sort_values("id").reset_index(drop=True)

        return df

    # ──────────────────────────────────────────
    # UPDATE ANOMALY FLAG
    # ──────────────────────────────────────────
    def update_anomaly_flags(self, anomaly_ids: list[int]):
        """
        Mark specific pipeline run IDs as anomalies in the database.
        
        Args:
            anomaly_ids (list[int]): List of row IDs flagged as anomalies.
        """
        if not anomaly_ids:
            print("[METRICS] No anomalies to flag.")
            return

        placeholders = ",".join("?" * len(anomaly_ids))
        query = f"""
        UPDATE pipeline_metrics 
        SET is_anomaly = 1 
        WHERE id IN ({placeholders});
        """
        with self._get_connection() as conn:
            conn.execute(query, anomaly_ids)
            conn.commit()

        print(f"[METRICS] ⚠️  Flagged {len(anomaly_ids)} anomalies in database.")

    # ──────────────────────────────────────────
    # SUMMARY STATS
    # ──────────────────────────────────────────
    def get_summary_stats(self) -> dict:
        """
        Returns high-level summary statistics for the dashboard.
        
        Returns:
            dict: Key stats like total runs, avg runtime, anomaly count.
        """
        query = """
        SELECT
            COUNT(*)                          AS total_runs,
            ROUND(AVG(total_runtime_sec), 3)  AS avg_runtime_sec,
            ROUND(MAX(total_runtime_sec), 3)  AS max_runtime_sec,
            ROUND(MIN(total_runtime_sec), 3)  AS min_runtime_sec,
            SUM(records_loaded)               AS total_records_loaded,
            SUM(error_count)                  AS total_errors,
            SUM(is_anomaly)                   AS total_anomalies,
            SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS successful_runs
        FROM pipeline_metrics;
        """
        with self._get_connection() as conn:
            cursor = conn.execute(query)
            row = cursor.fetchone()
            columns = [desc[0] for desc in cursor.description]

        return dict(zip(columns, row))

    # ──────────────────────────────────────────
    # CLEAR ALL DATA (utility for dev/testing)
    # ──────────────────────────────────────────
    def clear_all_metrics(self):
        """Wipe all metrics data. Use only during development/testing."""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM pipeline_metrics;")
            conn.commit()
        print("[METRICS] 🗑️  All metrics cleared from database.")


# ──────────────────────────────────────────────
# QUICK TEST
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logger = MetricsLogger()

    # Insert a test record
    test_metrics = {
        "timestamp":               datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status":                  "success",
        "total_runtime_sec":       4.321,
        "extract_runtime_sec":     1.200,
        "transform_runtime_sec":   2.100,
        "load_runtime_sec":        1.021,
        "records_extracted":       1050,
        "records_loaded":          998,
        "duplicates_removed":      52,
        "null_values_fixed":       30,
        "error_count":             0,
    }

    logger.log_metrics(test_metrics)

    # Fetch and display
    df = logger.get_all_metrics()
    print(f"\n[TEST] Rows in DB: {len(df)}")
    print(df.to_string(index=False))

    # Summary
    stats = logger.get_summary_stats()
    print(f"\n[TEST] Summary Stats:")
    for k, v in stats.items():
        print(f"  {k}: {v}")


## 🗄️ Database Schema Diagram
'''
TABLE: pipeline_metrics
┌─────────────────────────┬─────────┬──────────────────────────────┐
│ Column                  │ Type    │ Purpose                      │
├─────────────────────────┼─────────┼──────────────────────────────┤
│ id (PK)                 │ INTEGER │ Auto-increment run ID        │
│ timestamp               │ TEXT    │ When the run happened        │
│ status                  │ TEXT    │ success / failed             │
│ total_runtime_sec       │ REAL    │ End-to-end pipeline duration │
│ extract_runtime_sec     │ REAL    │ Extract stage duration       │
│ transform_runtime_sec   │ REAL    │ Transform stage duration     │
│ load_runtime_sec        │ REAL    │ Load stage duration          │
│ records_extracted       │ INTEGER │ Raw row count                │
│ records_loaded          │ INTEGER │ Clean row count after ETL    │
│ duplicates_removed      │ INTEGER │ Data quality metric          │
│ null_values_fixed       │ INTEGER │ Data quality metric          │
│ error_count             │ INTEGER │ Errors during run            │
│ is_anomaly              │ INTEGER │ 0=normal, 1=anomaly (ML set) │
└─────────────────────────┴─────────┴──────────────────────────────┘

'''