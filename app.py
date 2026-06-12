"""
Tesla Stock Price Prediction — Streamlit App
=============================================
Loads pre-trained SimpleRNN / LSTM models (trained in the companion notebook),
fetches the latest TSLA price history, and predicts the next 1 / 5 / 10-day
closing prices.

Folder layout expected:
    app.py
    requirements.txt
    data/TSLA.csv               <- the same historical CSV used for training
    models/best_LSTM_h1.keras
    models/best_LSTM_h5.keras
    models/best_LSTM_h10.keras
    models/best_SimpleRNN_h1.keras
    models/best_SimpleRNN_h5.keras
    models/best_SimpleRNN_h10.keras
    models/best_LSTM_opt_h1.keras        (optional, if you ran GridSearchCV step)
    models/best_LSTM_opt_h5.keras
    ... etc
"""

import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from sklearn.preprocessing import MinMaxScaler

# TensorFlow / Keras
import tensorflow as tf

# -----------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------
WINDOW_SIZE = 60          # must match the notebook (sliding window length)
HORIZONS = [1, 5, 10]     # prediction horizons supported

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH = os.path.join(BASE_DIR, "data", "TSLA.csv")

st.set_page_config(
    page_title="Tesla Stock Price Predictor",
    page_icon="📈",
    layout="wide",
)

# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def model_filename(architecture: str, optimized: bool, horizon: int) -> str:
    """Reproduce the exact filenames saved by ModelCheckpoint in the notebook."""
    suffix = "_opt" if optimized else ""
    return f"best_{architecture}{suffix}_h{horizon}.keras"


@st.cache_data(show_spinner=False)
def load_historical_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df.set_index("Date", inplace=True)
    df.sort_index(inplace=True)
    return df


@st.cache_resource(show_spinner=False)
def fit_scaler(close_values: np.ndarray) -> MinMaxScaler:
    """Fit the SAME way as the notebook: MinMaxScaler on the full Close series."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(close_values)
    return scaler


@st.cache_resource(show_spinner=False)
def load_keras_model(path: str):
    return tf.keras.models.load_model(path)


@st.cache_data(ttl=60 * 30, show_spinner=False)  # refresh every 30 minutes
def fetch_live_tsla(period: str = "2y") -> pd.DataFrame:
    """Fetch recent TSLA OHLCV data via yfinance."""
    import yfinance as yf

    data = yf.download("TSLA", period=period, interval="1d", progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data.index = pd.to_datetime(data.index)
    return data


def get_recent_close_series(hist_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """
    Try to fetch live data; fall back to the static TSLA.csv tail if the
    live fetch fails (e.g. no internet access on the deployment host).
    Returns (dataframe_with_Close_column, source_label).
    """
    try:
        live = fetch_live_tsla()
        if live is not None and len(live) >= WINDOW_SIZE and "Close" in live.columns:
            return live[["Close"]].dropna(), "live (yfinance)"
    except Exception:
        pass
    # Fallback to the bundled historical CSV
    return hist_df[["Close"]].dropna(), "bundled TSLA.csv (offline fallback)"


def next_business_days(start_date: pd.Timestamp, n: int) -> list:
    days = []
    d = start_date
    while len(days) < n:
        d = d + timedelta(days=1)
        if d.weekday() < 5:  # Mon-Fri
            days.append(d)
    return days


def predict_horizon(model, recent_close: np.ndarray, scaler: MinMaxScaler, horizon: int) -> np.ndarray:
    """recent_close: 1D array of the last WINDOW_SIZE close prices (most recent last)."""
    window = recent_close[-WINDOW_SIZE:].reshape(-1, 1)
    scaled = scaler.transform(window)
    X = scaled.reshape(1, WINDOW_SIZE, 1)
    pred_scaled = model.predict(X, verbose=0)
    pred = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    return pred[:horizon]


# -----------------------------------------------------------------------
# Sidebar — model selection
# -----------------------------------------------------------------------
st.sidebar.title("⚙️ Model Settings")

architecture = st.sidebar.selectbox("Model architecture", ["LSTM", "SimpleRNN"], index=0)
use_optimized = st.sidebar.checkbox(
    "Use GridSearchCV-optimized weights (if available)", value=True
)
horizon = st.sidebar.radio("Prediction horizon", HORIZONS, index=0, format_func=lambda h: f"{h}-day")

selected_filename = model_filename(architecture, use_optimized, horizon)
selected_path = os.path.join(MODELS_DIR, selected_filename)

# If the optimized model isn't available, fall back to default automatically
if use_optimized and not os.path.exists(selected_path):
    fallback_filename = model_filename(architecture, False, horizon)
    fallback_path = os.path.join(MODELS_DIR, fallback_filename)
    if os.path.exists(fallback_path):
        st.sidebar.info(
            f"Optimized weights `{selected_filename}` not found — using `{fallback_filename}` instead."
        )
        selected_filename = fallback_filename
        selected_path = fallback_path

st.sidebar.markdown("---")
st.sidebar.caption(f"Model file: `{selected_filename}`")
if os.path.exists(MODELS_DIR):
    available = sorted(f for f in os.listdir(MODELS_DIR) if f.endswith(".keras"))
    with st.sidebar.expander("Available model files"):
        if available:
            for f in available:
                st.write(("✅ " if f == selected_filename else "▫️ ") + f)
        else:
            st.write("No `.keras` files found in `models/`.")

# -----------------------------------------------------------------------
# Main page
# -----------------------------------------------------------------------
st.title("📈 Tesla (TSLA) Stock Price Prediction")
st.markdown(
    "Predicts Tesla's closing price for the next **1, 5, or 10 trading days** "
    "using a SimpleRNN / LSTM model trained on historical OHLCV data."
)

# --- Load historical CSV (used to fit the scaler, exactly as in training) ---
if not os.path.exists(DATA_PATH):
    st.error(
        f"Could not find `data/TSLA.csv`. Please add the same TSLA.csv used "
        f"for training to the `data/` folder."
    )
    st.stop()

hist_df = load_historical_csv(DATA_PATH)
scaler = fit_scaler(hist_df[["Close"]].values)

# --- Load model ---
if not os.path.exists(selected_path):
    st.error(
        f"Model file `{selected_filename}` not found in `models/`. "
        f"Copy the `.keras` checkpoint produced by the training notebook into "
        f"the `models/` folder and redeploy."
    )
    st.stop()

with st.spinner("Loading model..."):
    model = load_keras_model(selected_path)

# --- Get recent price data (live, with offline fallback) ---
with st.spinner("Fetching latest TSLA price data..."):
    recent_df, source_label = get_recent_close_series(hist_df)

st.caption(f"Data source: **{source_label}** · Last available date: **{recent_df.index[-1].date()}**")

if len(recent_df) < WINDOW_SIZE:
    st.error(
        f"Need at least {WINDOW_SIZE} days of price history to make a prediction, "
        f"only found {len(recent_df)}."
    )
    st.stop()

# --- Run prediction ---
recent_close = recent_df["Close"].values
predictions = predict_horizon(model, recent_close, scaler, horizon)
future_dates = next_business_days(recent_df.index[-1], horizon)

# -----------------------------------------------------------------------
# Layout: chart + prediction table
# -----------------------------------------------------------------------
col1, col2 = st.columns([3, 1])

with col1:
    plot_history = recent_df.tail(120)  # last ~6 months for context

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_history.index,
            y=plot_history["Close"],
            mode="lines",
            name="Historical Close",
            line=dict(color="#1f77b4"),
        )
    )

    # Connect last historical point to the first prediction for a continuous line
    pred_x = [recent_df.index[-1]] + future_dates
    pred_y = [float(recent_close[-1])] + list(predictions)

    fig.add_trace(
        go.Scatter(
            x=pred_x,
            y=pred_y,
            mode="lines+markers",
            name=f"{architecture} Prediction",
            line=dict(color="#d62728", dash="dash"),
            marker=dict(size=7),
        )
    )

    fig.update_layout(
        title=f"TSLA Close Price — {horizon}-Day Forecast ({architecture}{' Optimized' if use_optimized and 'opt' in selected_filename else ''})",
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        height=480,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Predicted Prices")
    last_price = float(recent_close[-1])
    st.metric("Last Close", f"${last_price:,.2f}", help=f"As of {recent_df.index[-1].date()}")

    pred_table = pd.DataFrame(
        {
            "Date": [d.date() for d in future_dates],
            "Predicted Close": [f"${p:,.2f}" for p in predictions],
            "Change vs Last Close": [f"{(p - last_price) / last_price * 100:+.2f}%" for p in predictions],
        }
    )
    st.dataframe(pred_table, hide_index=True, use_container_width=True)

st.markdown("---")
with st.expander("ℹ️ About this app"):
    st.markdown(
        f"""
        - **Model**: `{selected_filename}` (input window = {WINDOW_SIZE} days of Close price)
        - **Scaler**: MinMaxScaler fitted on the full historical Close price series from `data/TSLA.csv`,
          identical to the preprocessing used during training.
        - **Live data**: fetched from Yahoo Finance via `yfinance`. If unavailable
          (e.g. blocked network on the host), the app falls back to the bundled
          `TSLA.csv` history.
        - Predictions are for **educational / demonstration purposes only** and
          should not be used for real financial decisions.
        """
    )
