import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
import time

st.set_page_config(page_title="Real-Time Stock Scanner", layout="wide")

# ---------------------------------------------------------------------
# SAFE YAHOO FINANCE DOWNLOAD (MULTI-INTERVAL + MULTI-PERIOD FALLBACK)
# ---------------------------------------------------------------------
@st.cache_data(ttl=300)
def safe_yf_download(symbol: str):
    intervals = ["10m", "15m", "30m", "60m", "1h", "1d"]
    periods = ["7d", "14d", "30d", "60d"]

    for interval in intervals:
        for period in periods:
            try:
                df = yf.download(
                    symbol,
                    interval=interval,
                    period=period,
                    progress=False
                )
                if df is not None and not df.empty and len(df) > 20:
                    df["__interval_used"] = interval
                    df["__period_used"] = period
                    return df
            except:
                continue

    return None


# ---------------------------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------------------------
st.sidebar.header("Scanner Controls")

scan_mode = st.sidebar.radio("Scan mode", ["Single symbol", "Multi-scan"])

symbol = st.sidebar.selectbox(
    "Select Stock",
    [
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS",
        "INFY.NS", "ICICIBANK.NS", "LT.NS",
        "ITC.NS", "SBIN.NS", "BHARTIARTL.NS",
        "APOLLOHOSP.NS", "ASIANPAINT.NS", "MARUTI.NS",
        "NESTLEIND.NS", "TITAN.NS", "ULTRACEMCO.NS",
        "GRASIM.NS", "WIPRO.NS", "POWERGRID.NS",
        "HCLTECH.NS", "SUNPHARMA.NS"
    ],
)

auto_refresh = st.sidebar.slider("Auto-refresh (seconds)", 10, 300, 30)


# ---------------------------------------------------------------------
# MAIN HEADER
# ---------------------------------------------------------------------
st.title("📈 Real-Time Stock Scanner + Indicators")

st.info(f"Last run: {time.strftime('%Y-%m-%d %H:%M:%S')}")


# ---------------------------------------------------------------------
# FETCH DATA SAFELY
# ---------------------------------------------------------------------
df = safe_yf_download(symbol)

if df is None or df.empty:
    st.error("❌ Could not fetch intraday data for the selected symbol.")
    st.stop()

# safe because df is valid
last = df.iloc[-1]
interval_used = df["__interval_used"].iloc[-1]
period_used = df["__period_used"].iloc[-1]


# ---------------------------------------------------------------------
# SAFE METRIC EXTRACTION (fix for Series.__format__)
# ---------------------------------------------------------------------
close_val = float(last["Close"])
high_val = float(last["High"])
low_val = float(last["Low"])
vol_val = float(last["Volume"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Last Price", f"{close_val:.2f}")
c2.metric("Day High", f"{high_val:.2f}")
c3.metric("Day Low", f"{low_val:.2f}")
c4.metric("Volume", f"{int(vol_val)}")


# ---------------------------------------------------------------------
# BASIC INDICATORS
# ---------------------------------------------------------------------
df["SMA20"] = df["Close"].rolling(20).mean()
df["SMA50"] = df["Close"].rolling(50).mean()

df["RSI"] = (
    100 - (100 / (1 + (
        df["Close"].diff().clip(lower=0).rolling(14).mean() /
        df["Close"].diff().clip(upper=0).abs().rolling(14).mean()
    )))
)


# ---------------------------------------------------------------------
# DATA SUMMARY DISPLAY
# ---------------------------------------------------------------------
st.subheader(f"📌 {symbol} — Latest Data")
st.write(f"📊 Interval used: **{interval_used}** | ⏳ Period used: **{period_used}**")


# ---------------------------------------------------------------------
# CANDLESTICK + SMA CHART
# ---------------------------------------------------------------------
st.subheader("📉 Price Chart with SMA20 & SMA50")

fig = go.Figure()
fig.add_trace(go.Candlestick(
    x=df.index,
    open=df["Open"],
    high=df["High"],
    low=df["Low"],
    close=df["Close"],
    name="Price"
))
fig.add_trace(go.Scatter(x=df.index, y=df["SMA20"], name="SMA20"))
fig.add_trace(go.Scatter(x=df.index, y=df["SMA50"], name="SMA50"))

fig.update_layout(height=500)
st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------
# AUTO REFRESH (HTML META REFRESH)
# ---------------------------------------------------------------------
st.markdown(
    f"""
    <meta http-equiv="refresh" content="{auto_refresh}">
    """,
    unsafe_allow_html=True,
)
