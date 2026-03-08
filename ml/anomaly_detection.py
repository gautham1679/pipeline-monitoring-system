# ml/anomaly_detection.py

import pandas as pd
import numpy as np
import os
import sys
import pickle
from datetime import datetime
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from monitoring.metrics_logger import MetricsLogger

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────
MODEL_DIR  = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ml")
MODEL_PATH = os.path.join(MODEL_DIR, "isolation_forest.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

# Features the model trains on
FEATURE_COLUMNS = [
    "total_runtime_sec",
    "extract_runtime_sec",
    "transform_runtime_sec",
    "load_runtime_sec",
    "records_extracted",
    "records_loaded",
    "duplicates_removed",
    "null_values_fixed",
    "error_count",
]

MIN_ROWS_REQUIRED = 10  # Minimum runs needed before training


# ──────────────────────────────────────────────
# ANOMALY DETECTOR CLASS
# ──────────────────────────────────────────────
class AnomalyDetector:
    """
    Isolation Forest-based anomaly detector for pipeline metrics.

    Workflow:
        1. load_data()       → Pull metrics from SQLite
        2. train()           → Fit IsolationForest + StandardScaler
        3. predict()         → Score all runs, flag anomalies
        4. save_model()      → Persist model to disk
        5. load_model()      → Reload model for dashboard use
    """

    def __init__(self, contamination: float = 0.1):
        """
        Args:
            contamination: Expected proportion of anomalies (0.0 - 0.5).
                           0.1 = expect ~10% of runs to be anomalous.
        """
        self.contamination = contamination
        self.model = None
        self.scaler = None
        self.logger = MetricsLogger()

    # ──────────────────────────────────────────
    # LOAD DATA
    # ──────────────────────────────────────────
    def load_data(self) -> pd.DataFrame:
        """Fetch all pipeline metrics from SQLite."""
        df = self.logger.get_all_metrics()

        if df.empty:
            raise ValueError("[ML] No data found in database. Run the pipeline first.")

        if len(df) < MIN_ROWS_REQUIRED:
            raise ValueError(
                f"[ML] Need at least {MIN_ROWS_REQUIRED} pipeline runs to train. "
                f"Currently have {len(df)}."
            )

        print(f"[ML] Loaded {len(df)} pipeline runs from database.")
        return df

    # ──────────────────────────────────────────
    # PREPROCESS
    # ──────────────────────────────────────────
    def _preprocess(self, df: pd.DataFrame) -> np.ndarray:

        # Select only the features we want
        X = df[FEATURE_COLUMNS].copy()

        # Ensure all columns are numeric
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")

        # Fill missing values with median
        X = X.fillna(X.median())

        return X

    # ──────────────────────────────────────────
    # TRAIN
    # ──────────────────────────────────────────
    def train(self, df: pd.DataFrame) -> "AnomalyDetector":
        """
        Fit StandardScaler + IsolationForest on pipeline metrics.

        Args:
            df: DataFrame from load_data()

        Returns:
            self (for method chaining)
        """
        print(f"[ML] Training Isolation Forest (contamination={self.contamination})...")

        X = self._preprocess(df)

        # Scale features — important for Isolation Forest
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # Train Isolation Forest
        self.model = IsolationForest(
            n_estimators=100,       # Number of trees
            contamination=self.contamination,
            random_state=42,
            bootstrap=False,
            n_jobs=-1               # Use all CPU cores
        )
        self.model.fit(X_scaled)

        print(f"[ML] ✅ Model trained on {len(df)} samples with {len(FEATURE_COLUMNS)} features.")
        return self

    # ──────────────────────────────────────────
    # PREDICT
    # ──────────────────────────────────────────
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Score pipeline runs and flag anomalies.

        IsolationForest returns:
            +1 → Normal
            -1 → Anomaly

        Args:
            df: DataFrame from load_data()

        Returns:
            DataFrame with added columns:
                - anomaly_score   : Raw isolation score (lower = more anomalous)
                - is_anomaly      : 1 if anomaly, 0 if normal
                - anomaly_label   : Human-readable label
        """
        if self.model is None or self.scaler is None:
            raise RuntimeError("[ML] Model not trained. Call train() first.")

        X = self._preprocess(df)
        X_scaled = self.scaler.transform(X)

        # Raw anomaly scores (more negative = more anomalous)
        df = df.copy()
        df["anomaly_score"] = self.model.decision_function(X_scaled)

        # Binary prediction: -1 = anomaly → convert to 1/0
        raw_predictions = self.model.predict(X_scaled)
        df["is_anomaly"]  = (raw_predictions == -1).astype(int)
        df["anomaly_label"] = df["is_anomaly"].map({0: "✅ Normal", 1: "⚠️ Anomaly"})

        anomaly_count = df["is_anomaly"].sum()
        print(f"[ML] Prediction complete → {anomaly_count} anomalies detected out of {len(df)} runs.")

        return df

    # ──────────────────────────────────────────
    # SAVE MODEL
    # ──────────────────────────────────────────
    def save_model(self):
        """Persist trained model and scaler to disk."""
        if self.model is None:
            raise RuntimeError("[ML] No trained model to save.")

        with open(MODEL_PATH, "wb") as f:
            pickle.dump(self.model, f)

        with open(SCALER_PATH, "wb") as f:
            pickle.dump(self.scaler, f)

        print(f"[ML] 💾 Model saved → {MODEL_PATH}")
        print(f"[ML] 💾 Scaler saved → {SCALER_PATH}")

    # ──────────────────────────────────────────
    # LOAD MODEL
    # ──────────────────────────────────────────
    def load_model(self) -> bool:
        """
        Load pre-trained model and scaler from disk.

        Returns:
            True if loaded successfully, False if no saved model found.
        """
        if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
            print("[ML] No saved model found. Will train fresh.")
            return False

        with open(MODEL_PATH, "rb") as f:
            self.model = pickle.load(f)

        with open(SCALER_PATH, "rb") as f:
            self.scaler = pickle.load(f)

        print("[ML] ✅ Model and scaler loaded from disk.")
        return True

    # ──────────────────────────────────────────
    # ANOMALY REPORT
    # ──────────────────────────────────────────
    def get_anomaly_report(self, df_scored: pd.DataFrame) -> pd.DataFrame:
        """
        Returns only the anomalous runs with key columns for inspection.

        Args:
            df_scored: Output DataFrame from predict()

        Returns:
            Filtered DataFrame of anomalous runs only.
        """
        anomalies = df_scored[df_scored["is_anomaly"] == 1].copy()
        anomalies = anomalies.sort_values("anomaly_score", ascending=True)

        report_cols = [
            "id", "timestamp", "status",
            "total_runtime_sec", "records_loaded",
            "error_count", "anomaly_score", "anomaly_label"
        ]

        return anomalies[report_cols].reset_index(drop=True)


# ──────────────────────────────────────────────
# FULL PIPELINE: TRAIN + PREDICT + STORE FLAGS
# ──────────────────────────────────────────────
def run_anomaly_detection():
    """
    End-to-end anomaly detection:
    1. Load data from SQLite
    2. Train Isolation Forest
    3. Predict anomalies
    4. Write flags back to database
    5. Print report
    """
    print("\n" + "="*50)
    print("  ANOMALY DETECTION RUN")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*50)

    detector = AnomalyDetector(contamination=0.1)
    logger   = MetricsLogger()

    # 1. Load
    df = detector.load_data()

    # 2. Train
    detector.train(df)

    # 3. Predict
    df_scored = detector.predict(df)

    # 4. Save flags back to DB
    anomaly_ids = df_scored[df_scored["is_anomaly"] == 1]["id"].tolist()
    logger.update_anomaly_flags(anomaly_ids)

    # 5. Save model
    detector.save_model()

    # 6. Print report
    report = detector.get_anomaly_report(df_scored)

    print(f"\n{'='*50}")
    print(f"  ANOMALY REPORT — {len(report)} anomalies found")
    print(f"{'='*50}")

    if report.empty:
        print("  ✅ No anomalies detected. Pipeline looks healthy!")
    else:
        print(report.to_string(index=False))

    print(f"\n[ML] Done. Results written to database.\n")
    return df_scored


# ──────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────
if __name__ == "__main__":
    run_anomaly_detection()

## 🧠 How Isolation Forest Works Here
'''
Pipeline Metrics (9 features)
        ↓
StandardScaler  →  Normalizes all features to same scale
        ↓
IsolationForest →  Builds 100 random trees
        ↓           Anomalies are isolated in fewer splits
  anomaly_score →  Negative = more isolated = more anomalous
        ↓
  is_anomaly    →  1 if in bottom 10% of scores, else 0
        ↓
  SQLite DB     →  is_anomaly column updated for dashboard

'''