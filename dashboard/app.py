# dashboard/app.py

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
import os
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from monitoring.metrics_logger import MetricsLogger
from ml.anomaly_detection import AnomalyDetector, run_anomaly_detection

# ──────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Pipeline Monitor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# CUSTOM CSS — Dark industrial theme
# ──────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Syne', sans-serif;
        background-color: #0a0a0f;
        color: #e2e8f0;
    }

    .main { background-color: #0a0a0f; }

    .stApp { background-color: #0a0a0f; }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #12121a 0%, #1a1a2e 100%);
        border: 1px solid #2d2d4e;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 12px;
        position: relative;
        overflow: hidden;
    }
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0;
        width: 4px; height: 100%;
        background: linear-gradient(180deg, #6366f1, #8b5cf6);
        border-radius: 4px 0 0 4px;
    }
    .metric-card.danger::before {
        background: linear-gradient(180deg, #ef4444, #f97316);
    }
    .metric-card.success::before {
        background: linear-gradient(180deg, #10b981, #06b6d4);
    }
    .metric-card.warning::before {
        background: linear-gradient(180deg, #f59e0b, #eab308);
    }

    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1;
    }
    .metric-label {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #64748b;
        margin-top: 6px;
    }

    /* Anomaly alert */
    .anomaly-alert {
        background: linear-gradient(135deg, #1f0a0a 0%, #2d1515 100%);
        border: 1px solid #7f1d1d;
        border-left: 4px solid #ef4444;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 6px 0;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        color: #fca5a5;
    }

    .normal-row {
        background: linear-gradient(135deg, #0a1f0f 0%, #0f2d1a 100%);
        border: 1px solid #14532d;
        border-left: 4px solid #10b981;
        border-radius: 8px;
        padding: 10px 18px;
        margin: 4px 0;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        color: #6ee7b7;
    }

    /* Section headers */
    .section-header {
        font-family: 'Syne', sans-serif;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.2em;
        text-transform: uppercase;
        color: #4f46e5;
        border-bottom: 1px solid #1e1e3a;
        padding-bottom: 8px;
        margin: 28px 0 16px 0;
    }

    /* Sidebar */
    .css-1d391kg, [data-testid="stSidebar"] {
        background-color: #0d0d16 !important;
        border-right: 1px solid #1e1e3a;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        color: white;
        border: none;
        border-radius: 8px;
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        font-size: 0.8rem;
        letter-spacing: 0.08em;
        padding: 10px 20px;
        transition: all 0.2s ease;
        width: 100%;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        transform: translateY(-1px);
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.4);
    }

    /* Dataframe */
    .stDataFrame { border-radius: 10px; overflow: hidden; }

    /* Status badge */
    .badge-success {
        background: #064e3b; color: #6ee7b7;
        padding: 2px 10px; border-radius: 20px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem; font-weight: 700;
    }
    .badge-danger {
        background: #7f1d1d; color: #fca5a5;
        padding: 2px 10px; border-radius: 20px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem; font-weight: 700;
    }

    /* Hide streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="#0a0a0f",
    plot_bgcolor="#0d0d16",
    font=dict(family="JetBrains Mono", color="#94a3b8", size=11),
    margin=dict(l=40, r=20, t=40, b=40),
    xaxis=dict(gridcolor="#1e1e3a", linecolor="#2d2d4e", showgrid=True),
    yaxis=dict(gridcolor="#1e1e3a", linecolor="#2d2d4e", showgrid=True),
)

def metric_card(value, label, card_type="default"):
    return f"""
    <div class="metric-card {card_type}">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """

@st.cache_data(ttl=30)
def load_data():
    logger = MetricsLogger()
    return logger.get_all_metrics()

@st.cache_data(ttl=30)
def load_summary():
    logger = MetricsLogger()
    return logger.get_summary_stats()


# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding: 8px 0 24px 0;">
        <div style="font-family: 'Syne', sans-serif; font-size: 1.4rem;
                    font-weight: 800; color: #f8fafc; letter-spacing: -0.02em;">
            ⚡ PIPELINE<br>
            <span style="color: #6366f1;">MONITOR</span>
        </div>
        <div style="font-size: 0.68rem; color: #475569; letter-spacing: 0.15em;
                    text-transform: uppercase; margin-top: 4px;">
            AI-Powered Observability
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Auto-refresh
    auto_refresh = st.toggle("Auto Refresh (30s)", value=False)
    if auto_refresh:
        import time
        st.caption("🔄 Dashboard auto-refreshing...")

    st.markdown("### ⚙️ Actions")

    # Run pipeline
    n_runs = st.slider("Pipeline Runs to Simulate", 1, 50, 10)
    if st.button("▶ Run ETL Pipeline"):
        with st.spinner(f"Running {n_runs} pipeline simulations..."):
            from pipeline.etl_pipeline import run_pipeline
            import time
            progress = st.progress(0)
            for i in range(n_runs):
                run_pipeline()
                progress.progress((i + 1) / n_runs)
                time.sleep(0.2)
            st.cache_data.clear()
        st.success(f"✅ {n_runs} runs complete!")

    st.markdown("---")

    # Run anomaly detection
    if st.button("🤖 Detect Anomalies"):
        with st.spinner("Training Isolation Forest..."):
            try:
                run_anomaly_detection()
                st.cache_data.clear()
                st.success("✅ Anomaly detection complete!")
            except ValueError as e:
                st.error(str(e))

    st.markdown("---")

    # Clear DB
    if st.button("🗑️ Clear All Data"):
        logger = MetricsLogger()
        logger.clear_all_metrics()
        st.cache_data.clear()
        st.warning("All data cleared.")

    st.markdown("---")
    st.markdown(
        f"<div style='font-size:0.65rem; color:#334155; text-align:center;'>"
        f"Last refreshed<br>{datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True
    )


# ──────────────────────────────────────────────
# MAIN DASHBOARD
# ──────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom: 28px;">
    <h1 style="font-family: 'Syne', sans-serif; font-size: 2rem;
               font-weight: 800; color: #f8fafc; margin: 0; letter-spacing: -0.03em;">
        Data Pipeline Health Monitor
    </h1>
    <p style="color: #475569; font-size: 0.85rem; margin-top: 6px;">
        Real-time ETL observability · ML anomaly detection · Performance analytics
    </p>
</div>
""", unsafe_allow_html=True)

# Load data
df = load_data()
summary = load_summary()



# Ensure numeric columns are numeric
numeric_cols = [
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

for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# ── No data state ──
if df.empty:
    st.markdown("""
    <div style="text-align:center; padding: 80px 40px; border: 1px dashed #2d2d4e;
                border-radius: 16px; margin-top: 40px;">
        <div style="font-size: 3rem; margin-bottom: 16px;">📭</div>
        <div style="font-size: 1.2rem; font-weight: 700; color: #64748b;">No Pipeline Data Yet</div>
        <div style="color: #475569; margin-top: 8px; font-size: 0.85rem;">
            Use the sidebar to run the ETL pipeline and generate metrics.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ──────────────────────────────────────────────
# SECTION 1 — KPI CARDS
# ──────────────────────────────────────────────
st.markdown('<div class="section-header">── System Overview</div>', unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)

total_runs      = summary.get("total_runs", 0) or 0
avg_runtime     = summary.get("avg_runtime_sec", 0) or 0
total_records   = summary.get("total_records_loaded", 0) or 0
total_anomalies = summary.get("total_anomalies", 0) or 0
success_runs    = summary.get("successful_runs", 0) or 0
success_rate    = round((success_runs / total_runs * 100), 1) if total_runs > 0 else 0

with c1:
    st.markdown(metric_card(f"{total_runs}", "Total Runs"), unsafe_allow_html=True)
with c2:
    st.markdown(metric_card(f"{avg_runtime:.2f}s", "Avg Runtime", "warning"), unsafe_allow_html=True)
with c3:
    st.markdown(metric_card(f"{total_records:,}", "Records Loaded", "success"), unsafe_allow_html=True)
with c4:
    card_type = "danger" if total_anomalies > 0 else "success"
    st.markdown(metric_card(f"{total_anomalies}", "Anomalies", card_type), unsafe_allow_html=True)
with c5:
    card_type = "success" if success_rate >= 95 else "warning" if success_rate >= 80 else "danger"
    st.markdown(metric_card(f"{success_rate}%", "Success Rate", card_type), unsafe_allow_html=True)


# ──────────────────────────────────────────────
# SECTION 2 — RUNTIME & RECORDS TREND
# ──────────────────────────────────────────────
st.markdown('<div class="section-header">── Performance Trends</div>', unsafe_allow_html=True)

col_left, col_right = st.columns(2)

with col_left:
    # Runtime trend with anomalies highlighted
    fig_runtime = go.Figure()

    # Normal runs
    normal_df  = df[df["is_anomaly"] == 0] if "is_anomaly" in df.columns else df
    anomaly_df = df[df["is_anomaly"] == 1] if "is_anomaly" in df.columns else pd.DataFrame()

    fig_runtime.add_trace(go.Scatter(
        x=normal_df["timestamp"],
        y=normal_df["total_runtime_sec"],
        mode="lines+markers",
        name="Normal",
        line=dict(color="#6366f1", width=2),
        marker=dict(size=5, color="#6366f1"),
    ))

    if not anomaly_df.empty:
        fig_runtime.add_trace(go.Scatter(
            x=anomaly_df["timestamp"],
            y=anomaly_df["total_runtime_sec"],
            mode="markers",
            name="Anomaly",
            marker=dict(size=12, color="#ef4444", symbol="x", line=dict(width=2, color="#ef4444")),
        ))

    # Average line
    avg_rt = df["total_runtime_sec"].mean()
    fig_runtime.add_hline(
        y=avg_rt, line_dash="dash",
        line_color="#f59e0b", opacity=0.6,
        annotation_text=f"avg {avg_rt:.2f}s",
        annotation_font_color="#f59e0b"
    )

    fig_runtime.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Pipeline Runtime (seconds)", font=dict(color="#f8fafc", size=13)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
        height=300,
    )
    st.plotly_chart(fig_runtime, use_container_width=True)

with col_right:
    # Records trend
    fig_records = go.Figure()

    fig_records.add_trace(go.Bar(
        x=df["timestamp"],
        y=df["records_extracted"],
        name="Extracted",
        marker_color="#334155",
        opacity=0.8,
    ))
    fig_records.add_trace(go.Bar(
        x=df["timestamp"],
        y=df["records_loaded"],
        name="Loaded",
        marker_color="#10b981",
        opacity=0.9,
    ))

    fig_records.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Records: Extracted vs Loaded", font=dict(color="#f8fafc", size=13)),
        barmode="overlay",
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
        height=300,
    )
    st.plotly_chart(fig_records, use_container_width=True)


# ──────────────────────────────────────────────
# SECTION 3 — STAGE BREAKDOWN & DATA QUALITY
# ──────────────────────────────────────────────
st.markdown('<div class="section-header">── Stage Breakdown & Data Quality</div>', unsafe_allow_html=True)

col3, col4 = st.columns(2)

with col3:
    # Stacked area — stage runtimes
    fig_stages = go.Figure()

    for stage, color in [
        ("extract_runtime_sec",   "#6366f1"),
        ("transform_runtime_sec", "#8b5cf6"),
        ("load_runtime_sec",      "#06b6d4"),
    ]:
        fig_stages.add_trace(go.Scatter(
            x=df["timestamp"],
            y=df[stage],
            mode="lines",
            name=stage.replace("_runtime_sec", "").title(),
            stackgroup="one",
            line=dict(color=color, width=1),
            fillcolor=color.replace(")", ", 0.4)").replace("rgb", "rgba") if "rgb" in color else color,
        ))

    fig_stages.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Runtime by Stage (stacked)", font=dict(color="#f8fafc", size=13)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
        height=280,
    )
    st.plotly_chart(fig_stages, use_container_width=True)

with col4:
    # Data quality over time
    fig_quality = go.Figure()

    fig_quality.add_trace(go.Scatter(
        x=df["timestamp"],
        y=df["duplicates_removed"],
        mode="lines+markers",
        name="Duplicates Removed",
        line=dict(color="#f59e0b", width=2),
        marker=dict(size=4),
    ))
    fig_quality.add_trace(go.Scatter(
        x=df["timestamp"],
        y=df["null_values_fixed"],
        mode="lines+markers",
        name="Nulls Fixed",
        line=dict(color="#ec4899", width=2),
        marker=dict(size=4),
    ))

    fig_quality.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Data Quality Metrics per Run", font=dict(color="#f8fafc", size=13)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
        height=280,
    )
    st.plotly_chart(fig_quality, use_container_width=True)


# ──────────────────────────────────────────────
# SECTION 4 — ANOMALY ALERTS
# ──────────────────────────────────────────────
st.markdown('<div class="section-header">── Anomaly Alerts</div>', unsafe_allow_html=True)

if "is_anomaly" not in df.columns or df["is_anomaly"].sum() == 0:
    st.markdown("""
    <div style="background:#0a1f0f; border:1px solid #14532d; border-radius:10px;
                padding:20px; text-align:center; color:#6ee7b7; font-size:0.9rem;">
        ✅ No anomalies detected. All pipeline runs look healthy.
        <br><small style="color:#374151;">Run anomaly detection from the sidebar to analyze metrics.</small>
    </div>
    """, unsafe_allow_html=True)
else:
    anomalies = df[df["is_anomaly"] == 1].sort_values("timestamp", ascending=False)

    st.markdown(f"""
    <div style="background:#1f0a0a; border:1px solid #7f1d1d; border-radius:10px;
                padding:14px 18px; margin-bottom:16px; color:#fca5a5; font-size:0.85rem;">
        ⚠️ <strong>{len(anomalies)} anomalous pipeline runs detected</strong> —
        review the runs below for potential issues.
    </div>
    """, unsafe_allow_html=True)

    for _, row in anomalies.iterrows():
        ts  = str(row["timestamp"])[:19]
        rt  = row["total_runtime_sec"]
        rec = int(row["records_loaded"])
        err = int(row["error_count"])
        sc  = round(float(row.get("anomaly_score", 0)), 4) if "anomaly_score" in row else "N/A"

        st.markdown(f"""
        <div class="anomaly-alert">
            ⚠️ &nbsp;<strong>Run ID #{int(row['id'])}</strong>
            &nbsp;|&nbsp; {ts}
            &nbsp;|&nbsp; Runtime: <strong>{rt}s</strong>
            &nbsp;|&nbsp; Records: <strong>{rec:,}</strong>
            &nbsp;|&nbsp; Errors: <strong>{err}</strong>
            &nbsp;|&nbsp; Score: <strong>{sc}</strong>
        </div>
        """, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# SECTION 5 — ANOMALY SCORE DISTRIBUTION
# ──────────────────────────────────────────────
if "anomaly_score" in df.columns and df["anomaly_score"].notna().any():
    st.markdown('<div class="section-header">── Anomaly Score Distribution</div>', unsafe_allow_html=True)

    col5, col6 = st.columns([2, 1])

    with col5:
        fig_score = go.Figure()
        fig_score.add_trace(go.Histogram(
            x=df["anomaly_score"],
            nbinsx=30,
            marker_color="#6366f1",
            opacity=0.8,
            name="All Runs",
        ))
        if not anomaly_df.empty and "anomaly_score" in anomaly_df.columns:
            fig_score.add_trace(go.Histogram(
                x=anomaly_df["anomaly_score"],
                nbinsx=15,
                marker_color="#ef4444",
                opacity=0.9,
                name="Anomalies",
            ))
        fig_score.update_layout(
            **PLOT_LAYOUT,
            title=dict(text="Isolation Forest Score Distribution", font=dict(color="#f8fafc", size=13)),
            barmode="overlay",
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
            height=280,
        )
        st.plotly_chart(fig_score, use_container_width=True)

    with col6:
        # Pie — normal vs anomaly
        counts = df["is_anomaly"].value_counts()
        labels = ["Normal" if i == 0 else "Anomaly" for i in counts.index]
        colors = ["#10b981" if i == 0 else "#ef4444" for i in counts.index]

        fig_pie = go.Figure(go.Pie(
            labels=labels,
            values=counts.values,
            hole=0.6,
            marker=dict(colors=colors, line=dict(color="#0a0a0f", width=3)),
        ))
        fig_pie.update_layout(
            **PLOT_LAYOUT,
            title=dict(text="Run Classification", font=dict(color="#f8fafc", size=13)),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
            height=280,
            showlegend=True,
        )
        st.plotly_chart(fig_pie, use_container_width=True)


# ──────────────────────────────────────────────
# SECTION 6 — RAW METRICS TABLE
# ──────────────────────────────────────────────
st.markdown('<div class="section-header">── Raw Metrics Log</div>', unsafe_allow_html=True)

display_df = df.copy()
display_df["timestamp"] = display_df["timestamp"].astype(str).str[:19]

if "is_anomaly" in display_df.columns:
    display_df["status_flag"] = display_df["is_anomaly"].map({0: "✅ Normal", 1: "⚠️ Anomaly"})

cols_to_show = [
    "id", "timestamp", "status",
    "total_runtime_sec", "records_extracted", "records_loaded",
    "duplicates_removed", "null_values_fixed", "error_count",
]
if "status_flag" in display_df.columns:
    cols_to_show.append("status_flag")

st.dataframe(
    display_df[cols_to_show].sort_values("id", ascending=False).reset_index(drop=True),
    use_container_width=True,
    height=320,
)


# ──────────────────────────────────────────────
# AUTO REFRESH
# ──────────────────────────────────────────────
if auto_refresh:
    import time
    time.sleep(30)
    st.rerun()

'''
## 🎨 Dashboard Layout
```
┌─ Sidebar ──────────┐  ┌─ Main Panel ─────────────────────────────┐
│ ⚡ PIPELINE MONITOR │  │  Data Pipeline Health Monitor             │
│                    │  ├──────────────────────────────────────────┤
│ Auto Refresh       │  │  KPI Cards: Runs | Runtime | Records |   │
│ Run ETL Pipeline   │  │            Anomalies | Success Rate       │
│ Detect Anomalies   │  ├──────────────────────────────────────────┤
│ Clear Data         │  │  Runtime Trend  |  Records Extracted/Loaded│
│                    │  ├──────────────────────────────────────────┤
└────────────────────┘  │  Stage Breakdown | Data Quality Metrics  │
                        ├──────────────────────────────────────────┤
                        │  ⚠️ Anomaly Alerts (per run cards)        │
                        ├──────────────────────────────────────────┤
                        │  Score Distribution | Normal/Anomaly Pie │
                        ├──────────────────────────────────────────┤
                        │  Raw Metrics Table (sortable)            │
                        └──────────────────────────────────────────┘
'''