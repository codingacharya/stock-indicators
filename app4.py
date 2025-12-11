import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
import numpy as np
import time

st.set_page_config(page_title="Advanced Real-Time Stock Scanner", layout="wide")

# --------------------------------------------------------------------------------
# SAFE DOWNLOAD (MULTI-INTERVAL + MULTI-PERIOD FALLBACK)
# --------------------------------------------------------------------------------
@st.cache_data(ttl=300)
def safe_yf_download(symbol: str):
    intervals = ["10m", "15m", "30m", "60m", "1d"]
    periods = ["7d", "14d", "30d"]

    for interval in intervals:
        for period in periods:
            try:
                df = yf.download(symbol, interval=interval, period=period, progress=False)
                if df is not None and not df.empty and len(df) > 20:
                    df["interval_used"] = interval
                    df["period_used"] = period
                    return df
            except:
                pass
    return None


# Sidebar
st.sidebar.header("Scanner Controls")
symbol = st.sidebar.selectbox("Select Stock", [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS",
    "ICICIBANK.NS", "LT.NS", "ITC.NS", "SBIN.NS"
])
refresh = st.sidebar.slider("Auto-refresh (seconds)", 10, 300, 30)

# Title
st.title("📈 Advanced Technical Dashboard — Real-Time Stock Scanner")
st.caption(f"Last updated: **{time.strftime('%Y-%m-%d %H:%M:%S')}**")

# Fetch data
df = safe_yf_download(symbol)
if df is None or df.empty:
    st.error("❌ Could not fetch intraday data. Try another symbol or interval.")
    st.stop()

# Extract last row safely
last = df.iloc[-1]
close_val = float(last["Close"])
high_val = float(last["High"])
low_val = float(last["Low"])
vol_val = float(last["Volume"])
interval_used = df["interval_used"].iloc[-1]
period_used = df["period_used"].iloc[-1]

# Indicators
df["SMA20"] = df["Close"].rolling(20).mean()
df["SMA50"] = df["Close"].rolling(50).mean()

# RSI
delta = df["Close"].diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = delta.clip(upper=0).abs().rolling(14).mean()
df["RSI"] = 100 - (100 / (1 + (gain / loss)))

# ATR
df["H-L"] = df["High"] - df["Low"]
df["H-PC"] = abs(df["High"] - df["Close"].shift(1))
df["L-PC"] = abs(df["Low"] - df["Close"].shift(1))
df["TR"] = df[["H-L", "H-PC", "L-PC"]].max(axis=1)
df["ATR"] = df["TR"].rolling(14).mean()

# MACD (standard: 12, 26, 9)
df["EMA12"] = df["Close"].ewm(span=12, adjust=False).mean()
df["EMA26"] = df["Close"].ewm(span=26, adjust=False).mean()
df["MACD"] = df["EMA12"] - df["EMA26"]
df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
df["MACD_hist"] = df["MACD"] - df["MACD_signal"]

# Summary metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("Last Price", f"{close_val:.2f}")
c2.metric("Day High", f"{high_val:.2f}")
c3.metric("Day Low", f"{low_val:.2f}")
c4.metric("Volume", f"{int(vol_val)}")

st.write(f"Interval used: **{interval_used}** | Period used: **{period_used}**")

# --------------------------------------------------------------------------------
# CHART 1 — Candlestick + SMA20 + SMA50
# --------------------------------------------------------------------------------
st.subheader("📉 Price Chart with SMA20 & SMA50")

fig1 = go.Figure()

fig1.add_trace(go.Candlestick(
    x=df.index,
    open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
    name="Price"
))
fig1.add_trace(go.Scatter(x=df.index, y=df["SMA20"], mode="lines", name="SMA20"))
fig1.add_trace(go.Scatter(x=df.index, y=df["SMA50"], mode="lines", name="SMA50"))

fig1.update_layout(height=500)
st.plotly_chart(fig1, use_container_width=True)

# --------------------------------------------------------------------------------
# CHART 2 — Volume
# --------------------------------------------------------------------------------
st.subheader("📊 Volume")

fig2 = go.Figure()
fig2.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume"))
fig2.update_layout(height=250)
st.plotly_chart(fig2, use_container_width=True)

# --------------------------------------------------------------------------------
# CHART 3 — RSI
# --------------------------------------------------------------------------------
st.subheader("📉 Relative Strength Index (RSI)")

fig3 = go.Figure()
fig3.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI"))
fig3.add_hrect(y0=70, y1=100, fillcolor="red", opacity=0.15, line_width=0)
fig3.add_hrect(y0=0, y1=30, fillcolor="green", opacity=0.15, line_width=0)
fig3.update_layout(height=250)
st.plotly_chart(fig3, use_container_width=True)

# --------------------------------------------------------------------------------
# CHART 4 — MACD
# --------------------------------------------------------------------------------
st.subheader("📈 MACD (12, 26, 9)")

fig4 = go.Figure()
fig4.add_trace(go.Bar(x=df.index, y=df["MACD_hist"], name="Histogram"))
fig4.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD"))
fig4.add_trace(go.Scatter(x=df.index, y=df["MACD_signal"], name="Signal"))
fig4.update_layout(height=300)
st.plotly_chart(fig4, use_container_width=True)

# --------------------------------------------------------------------------------
# CHART 5 — ATR
# --------------------------------------------------------------------------------
st.subheader("📈 ATR (Average True Range)")

fig5 = go.Figure()
fig5.add_trace(go.Scatter(x=df.index, y=df["ATR"], name="ATR"))
fig5.update_layout(height=250)
st.plotly_chart(fig5, use_container_width=True)

# --------------------------------------------------------------------------------
# TABLE — Summary Values
# --------------------------------------------------------------------------------
st.subheader("📋 Technical Summary Table")

summary_df = pd.DataFrame({
    "Value": [
        close_val,
        df["SMA20"].iloc[-1],
        df["SMA50"].iloc[-1],
        df["RSI"].iloc[-1],
        df["ATR"].iloc[-1],
        df["MACD"].iloc[-1],
        df["MACD_signal"].iloc[-1]
    ]
}, index=[
    "Last Price",
    "SMA20",
    "SMA50",
    "RSI",
    "ATR",
    "MACD",
    "MACD Signal"
])

st.dataframe(summary_df.style.format("{:.2f}"), use_container_width=True)

# --------------------------------------------------------------------------------
# SIGNAL TABLE — Bullish / Bearish
# --------------------------------------------------------------------------------
st.subheader("📊 Indicator Signals")

signals = {
    "Price > SMA20": close_val > summary_df.loc["SMA20", "Value"],
    "Price > SMA50": close_val > summary_df.loc["SMA50", "Value"],
    "RSI > 50": summary_df.loc["RSI", "Value"] > 50,
    "MACD > Signal": summary_df.loc["MACD", "Value"] > summary_df.loc["MACD Signal", "Value"],
}

signal_df = pd.DataFrame({
    "Indicator": list(signals.keys()),
    "Signal": ["Bullish" if v else "Bearish" for v in signals.values()]
})

st.dataframe(signal_df, use_container_width=True)

# AUTO REFRESH
st.markdown(f"<meta http-equiv='refresh' content='{refresh}'>", unsafe_allow_html=True)
