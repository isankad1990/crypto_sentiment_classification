from __future__ import annotations

import pandas as pd
import streamlit as st
import plotly.express as px

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRED_PATH = ROOT / "outputs" / "predictions.csv"

st.set_page_config(page_title="Crypto News Sentiment Dashboard", layout="wide")

st.title("Crypto News Sentiment Dashboard")
st.caption("Trends over time, by cryptocurrency, and by source (batch-scored predictions).")

if not PRED_PATH.exists():
    st.error(f"Missing predictions file: {PRED_PATH}. Run: `python -m src.pipeline score` first.")
    st.stop()

df = pd.read_csv(PRED_PATH)

# Try to parse datetime if present
for col in ["date", "published_at", "timestamp"]:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
        date_col = col
        break
else:
    date_col = None

sent_col = "predicted_sentiment" if "predicted_sentiment" in df.columns else None
if sent_col is None:
    st.error("No 'predicted_sentiment' column found. Run batch scoring.")
    st.stop()

# Filters
left, mid, right = st.columns(3)

crypto_col = "crypto" if "crypto" in df.columns else ("subject" if "subject" in df.columns else None)
source_col = "source" if "source" in df.columns else None

with left:
    if crypto_col:
        crypto_vals = sorted([x for x in df[crypto_col].dropna().unique().tolist() if str(x).strip() != ""])
        crypto_sel = st.multiselect("Cryptocurrency", crypto_vals, default=crypto_vals[:3] if len(crypto_vals) >= 3 else crypto_vals)
    else:
        crypto_sel = None

with mid:
    if source_col:
        source_vals = sorted([x for x in df[source_col].dropna().unique().tolist() if str(x).strip() != ""])
        source_sel = st.multiselect("Source", source_vals, default=source_vals[:3] if len(source_vals) >= 3 else source_vals)
    else:
        source_sel = None

with right:
    agg = st.selectbox("Time aggregation", ["Daily", "Weekly"], index=1)

fdf = df.copy()
if crypto_col and crypto_sel:
    fdf = fdf[fdf[crypto_col].isin(crypto_sel)]
if source_col and source_sel:
    fdf = fdf[fdf[source_col].isin(source_sel)]

# ---- Trend over time
st.subheader("Sentiment trend over time")

if date_col and fdf[date_col].notna().any():
    tmp = fdf.dropna(subset=[date_col]).copy()
    tmp["date_bucket"] = tmp[date_col].dt.floor("D")
    if agg == "Weekly":
        tmp["date_bucket"] = tmp[date_col].dt.to_period("W").dt.start_time.dt.tz_localize("UTC")

    trend = (
        tmp.groupby(["date_bucket", sent_col])
        .size()
        .reset_index(name="count")
    )

    fig = px.line(trend, x="date_bucket", y="count", color=sent_col, markers=True)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No usable date column found. Add/rename a date column in your dataset mapping for time trends.")

# ---- Breakdown by crypto / source
st.subheader("Breakdown")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**By cryptocurrency**")
    if crypto_col:
        by_crypto = fdf.groupby([crypto_col, sent_col]).size().reset_index(name="count")
        fig2 = px.bar(by_crypto, x=crypto_col, y="count", color=sent_col, barmode="group")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No crypto column found. Update `COL_CRYPTO` in src/config.py if your dataset has it.")

with col2:
    st.markdown("**By source**")
    if source_col:
        by_source = fdf.groupby([source_col, sent_col]).size().reset_index(name="count")
        fig3 = px.bar(by_source, x=source_col, y="count", color=sent_col, barmode="group")
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("No source column found. Update `COL_SOURCE` in src/config.py if your dataset has it.")

# ---- Table
st.subheader("Sample predictions")
show_cols = []
for c in ["title", "headline", "text", "content"]:
    if c in fdf.columns:
        show_cols.append(c)
        break
if crypto_col:
    show_cols.append(crypto_col)
if source_col:
    show_cols.append(source_col)
if date_col:
    show_cols.append(date_col)
show_cols.append(sent_col)

st.dataframe(fdf[show_cols].head(50), use_container_width=True)
