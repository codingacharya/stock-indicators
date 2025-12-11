# streamlit_app.py
"""
NIFTY Auto Trading Streamlit App (paper-trading only)
Features:
 - Live NIFTY data (via yfinance)
 - Indicators: SMA(20), SMA(50), RSI(14), ATR(14)
 - Candlestick chart (Plotly)
 - Market sentiment (headline-based) using TextBlob (fallback to simple heuristic)
 - Simple ML prediction (LinearRegression for next close)
 - Auto trading signal generator (BUY / SELL / HOLD)
 - Paper-trading engine with position manager, stop-loss & target exit
 - Backtest panel (simple RSI+SMA strategy)
 - Telegram alerts (optional; set token/chat_id in sidebar)
 - Auto-refresh (streamlit-autorefresh)
Caveats:
 - This is for EDUCATIONAL / PAPER-TRADING purposes only.
 - Do NOT connect to a real broker with this code without adding safety checks.
"""

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from streamlit_autorefresh import st_autorefresh
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
import requests
import time

# Optional sentiment dependency
try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except Exception:
    TEXTBLOB_AVAILABLE = False

st.set_page_config(page_title="NIFTY Auto Trader — Paper Trading", layout="wide")
# Auto-refresh interval (seconds) — configurable in sidebar
DEFAULT_REFRESH_SEC = 30
refresh_interval = st.sidebar.number_input("Auto-refresh (seconds)", min_value=5, max_value=600, value=DEFAULT_REFRESH_SEC, step=5)
st_autorefresh(interval=refresh_interval * 1000, key="autorefresh")

st.title("📈 NIFTY Auto Trader — Paper Trading (Demo)")

# -------------------------
# Sidebar - Settings
# -------------------------
st.sidebar.header("Settings")
PAPER_TRADE_ENABLED = st.sidebar.checkbox("Enable Auto Paper Trading", value=True)
STOP_LOSS_PCT = st.sidebar.number_input("Stop-loss (%)", min_value=0.05, max_value=10.0, value=0.5, step=0.05) / 100.0
TARGET_PCT = st.sidebar.number_input("Target (%)", min_value=0.05, max_value=20.0, value=1.0, step=0.05) / 100.0
MA_SHORT = st.sidebar.number_input("SMA short window", min_value=5, max_value=200, value=20)
MA_LONG = st.sidebar.number_input("SMA long window", min_value=10, max_value=500, value=50)
RSI_WINDOW = st.sidebar.number_input("RSI window", min_value=5, max_value=50, value=14)
ATR_WINDOW = st.sidebar.number_input("ATR window", min_value=5, max_value=50, value=14)

st.sidebar.markdown("---")
st.sidebar.subheader("Telegram Alerts (optional)")
TELEGRAM_TOKEN = st.sidebar.text_input("Telegram Bot Token", value="", type="password")
TELEGRAM_CHAT_ID = st.sidebar.text_input("Telegram Chat ID", value="")
SEND_TELEGRAM = st.sidebar.checkbox("Send Telegram alerts", value=False) and (TELEGRAM_TOKEN != "" and TELEGRAM_CHAT_ID != "")

st.sidebar.markdown("---")
st.sidebar.markdown("Data & backtest settings")
history_days = st.sidebar.selectbox("History range", options=["5d", "10d", "30d", "60d"], index=0)

# -------------------------
# Utilities / Indicators
# -------------------------
@st.cache_data(ttl=20)
def download_nifty(interval="5m", period="5d"):
    # Note: yfinance uses ^NSEI as Nifty 50 index symbol
    ticker = yf.Ticker("^NSEI")
    df = ticker.history(period=period, interval=interval, auto_adjust=False)
    return df

def compute_indicators(df):
    df = df.copy()
    df["SMA_short"] = df["Close"].rolling(MA_SHORT).mean()
    df["SMA_long"] = df["Close"].rolling(MA_LONG).mean()

    # RSI
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/RSI_WINDOW, adjust=False).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1/RSI_WINDOW, adjust=False).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # ATR
    df["H-L"] = df["High"] - df["Low"]
    df["H-PC"] = (df["High"] - df["Close"].shift(1)).abs()
    df["L-PC"] = (df["Low"] - df["Close"].shift(1)).abs()
    df["TR"] = df[["H-L", "H-PC", "L-PC"]].max(axis=1)
    df["ATR"] = df["TR"].rolling(ATR_WINDOW).mean()

    return df

def generate_signal(latest_row):
    """
    Logic:
    - BUY if RSI < 30 AND SMA_short > SMA_long
    - SELL if RSI > 70 AND SMA_short < SMA_long
    - else HOLD
    """
    try:
        if latest_row["RSI"] < 30 and latest_row["SMA_short"] > latest_row["SMA_long"]:
            return "BUY"
        if latest_row["RSI"] > 70 and latest_row["SMA_short"] < latest_row["SMA_long"]:
            return "SELL"
    except Exception:
        pass
    return "HOLD"

# Simple ML predictor for next candle close
def predict_next_close(df):
    if len(df) < 10:
        return None
    df2 = df.reset_index().copy()
    df2["t"] = np.arange(len(df2))
    model = LinearRegression()
    model.fit(df2[["t"]], df2["Close"])
    next_t = np.array([[len(df2)]])
    pred = model.predict(next_t)[0]
    return float(pred)

def market_sentiment_score():
    """
    Try to use yfinance news headlines and TextBlob.
    If TextBlob not available, use simple heuristic: count bullish/bearish words.
    Returns value between approx -1 ... 1
    """
    try:
        ticker = yf.Ticker("^NSEI")
        news = ticker.news or []
        headlines = [item.get("title", "") for item in news[:10]]
        if not headlines:
            return 0.0, []
        scores = []
        for h in headlines:
            if TEXTBLOB_AVAILABLE:
                try:
                    scores.append(TextBlob(h).sentiment.polarity)
                except Exception:
                    scores.append(0.0)
            else:
                # fallback heuristic
                bull_words = ["up", "rise", "gain", "bull", "record", "beat", "surge", "strong"]
                bear_words = ["down", "drop", "fall", "loss", "bear", "weak", "slump", "decline"]
                h_low = h.lower()
                s = sum(1 for w in bull_words if w in h_low) - sum(1 for w in bear_words if w in h_low)
                scores.append(float(np.tanh(s)))  # compress to -1..1-ish
        avg = float(np.mean(scores)) if scores else 0.0
        return avg, headlines
    except Exception:
        return 0.0, []

# -------------------------
# Paper trading state init
# -------------------------
if "trades" not in st.session_state:
    st.session_state.trades = []  # each trade: dict {type, price, time}
if "last_signal" not in st.session_state:
    st.session_state.last_signal = "HOLD"
if "position" not in st.session_state:
    st.session_state.position = None  # {"side":"LONG"/"SHORT", "entry_price":float, "entry_time":...}

def valid_signal_to_execute(signal):
    # Avoid duplicate signals in same direction while position already exists
    if signal == "HOLD":
        return False
    if st.session_state.position is None:
        # allow both BUY/SELL to open position
        if signal == st.session_state.last_signal:
            # avoid repeated identical signals in succession (throttle)
            return False
        st.session_state.last_signal = signal
        return True
    else:
        # if we have a position, only allow exit-type signals
        side = st.session_state.position.get("side")
        if side == "LONG" and signal == "SELL":
            st.session_state.last_signal = signal
            return True
        if side == "SHORT" and signal == "BUY":
            st.session_state.last_signal = signal
            return True
    return False

def paper_trade_execute(signal, price):
    ts = pd.Timestamp.now(tz=pd.Timestamp.now().tz) if hasattr(pd.Timestamp.now(), "tz") else pd.Timestamp.now()
    if signal == "BUY":
        # open LONG or close SHORT
        if st.session_state.position is None:
            st.session_state.position = {"side": "LONG", "entry_price": price, "entry_time": str(ts)}
            st.session_state.trades.append({"type": "BUY", "price": float(price), "time": str(ts)})
        elif st.session_state.position["side"] == "SHORT":
            # close short -> record exit
            entry = st.session_state.position
            pnl_pct = (entry["entry_price"] - price) / entry["entry_price"] * 100.0
            st.session_state.trades.append({"type": "BUY_TO_COVER", "price": float(price), "time": str(ts), "pnl_pct": pnl_pct})
            st.session_state.position = None
    elif signal == "SELL":
        # open SHORT or close LONG
        if st.session_state.position is None:
            st.session_state.position = {"side": "SHORT", "entry_price": price, "entry_time": str(ts)}
            st.session_state.trades.append({"type": "SELL", "price": float(price), "time": str(ts)})
        elif st.session_state.position["side"] == "LONG":
            # close long -> record exit
            entry = st.session_state.position
            pnl_pct = (price - entry["entry_price"]) / entry["entry_price"] * 100.0
            st.session_state.trades.append({"type": "SELL_TO_CLOSE", "price": float(price), "time": str(ts), "pnl_pct": pnl_pct})
            st.session_state.position = None

def check_exit_conditions(current_price):
    # If in a position, check SL/TP
    pos = st.session_state.position
    if pos is None:
        return None
    side = pos["side"]
    entry_price = pos["entry_price"]
    if side == "LONG":
        if current_price <= entry_price * (1 - STOP_LOSS_PCT):
            return "EXIT_SL_LONG"
        if current_price >= entry_price * (1 + TARGET_PCT):
            return "EXIT_TP_LONG"
    else:  # SHORT
        if current_price >= entry_price * (1 + STOP_LOSS_PCT):
            return "EXIT_SL_SHORT"
        if current_price <= entry_price * (1 - TARGET_PCT):
            return "EXIT_TP_SHORT"
    return None

def handle_exit(exit_code, current_price):
    ts = pd.Timestamp.now()
    if exit_code is None:
        return
    if exit_code.startswith("EXIT"):
        if "LONG" in exit_code:
            # close long
            entry = st.session_state.position
            pnl_pct = (current_price - entry["entry_price"]) / entry["entry_price"] * 100.0
            st.session_state.trades.append({"type": exit_code, "price": float(current_price), "time": str(ts), "pnl_pct": pnl_pct})
            st.session_state.position = None
        elif "SHORT" in exit_code:
            entry = st.session_state.position
            pnl_pct = (entry["entry_price"] - current_price) / entry["entry_price"] * 100.0
            st.session_state.trades.append({"type": exit_code, "price": float(current_price), "time": str(ts), "pnl_pct": pnl_pct})
            st.session_state.position = None

def send_telegram_message(msg):
    if not SEND_TELEGRAM:
        return False
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        resp = requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": msg})
        return resp.status_code == 200
    except Exception:
        return False

# -------------------------
# Data fetch & main UI
# -------------------------
with st.spinner("Fetching NIFTY data..."):
    df = download_nifty(interval="5m", period=history_days)

if df is None or df.empty:
    st.error("Unable to fetch NIFTY data. Check your internet connection or yfinance availability.")
    st.stop()

df = compute_indicators(df)
latest = df.iloc[-1]
current_price = float(latest["Close"])

# Top row: price, prediction, sentiment
col1, col2, col3, col4 = st.columns([2, 2, 2, 3])

with col1:
    st.metric("NIFTY Current Price", f"{current_price:.2f}", delta=None)

with col2:
    pred = predict_next_close(df)
    if pred is not None:
        st.metric("Predicted Next Close", f"{pred:.2f}", delta=f"{(pred - current_price):+.2f}")
    else:
        st.info("Prediction: insufficient data")

with col3:
    sent_score, headlines = market_sentiment_score()
    if sent_score > 0.2:
        st.success(f"Sentiment: Bullish ({sent_score:.3f})")
    elif sent_score < -0.2:
        st.error(f"Sentiment: Bearish ({sent_score:.3f})")
    else:
        st.info(f"Sentiment: Neutral ({sent_score:.3f})")
    if st.checkbox("Show news headlines", value=False):
        for h in headlines:
            st.write("•", h)

with col4:
    st.write("Position Status")
    if st.session_state.position is None:
        st.info("No open position")
    else:
        pos = st.session_state.position
        st.write(f"Open: {pos['side']} at {pos['entry_price']:.2f} ({pos['entry_time']})")

# -------------------------
# Candlestick & indicators plot
# -------------------------
st.subheader("📊 Candlestick Chart (with SMA)")
fig = go.Figure(data=[go.Candlestick(
    x=df.index,
    open=df["Open"],
    high=df["High"],
    low=df["Low"],
    close=df["Close"],
    name="Price"
)])
# plot SMAs
if "SMA_short" in df.columns:
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_short"], name=f"SMA{MA_SHORT}", mode="lines"))
if "SMA_long" in df.columns:
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_long"], name=f"SMA{MA_LONG}", mode="lines"))
fig.update_layout(height=500, xaxis_rangeslider_visible=False)
st.plotly_chart(fig, use_container_width=True)

# Show indicators table snippet
st.subheader("Indicators Snapshot")
ind_snapshot = df[["Close", "SMA_short", "SMA_long", "RSI", "ATR"]].tail(10)
st.dataframe(ind_snapshot)

# -------------------------
# Signal generation and auto-execute
# -------------------------
signal = generate_signal(latest)
st.subheader("🤖 Auto Signal")
signal_color = {"BUY": "green", "SELL": "red", "HOLD": "blue"}
st.markdown(f"<h2 style='color:{signal_color.get(signal, 'black')};'>{signal}</h2>", unsafe_allow_html=True)

# Check for exit via SL/TP first
exit_code = check_exit_conditions(current_price)
if exit_code:
    handle_exit(exit_code, current_price)
    # notify
    msg = f"AUTO EXIT: {exit_code} @ {current_price:.2f}"
    st.warning(msg)
    send_telegram_message(msg)

# Execute trade if valid and PAPER_TRADE_ENABLED
if PAPER_TRADE_ENABLED and valid_signal_to_execute(signal):
    # Do not auto-trade HOLD
    if signal in ["BUY", "SELL"]:
        paper_trade_execute(signal, current_price)
        msg = f"AUTO TRADE EXECUTED: {signal} @ {current_price:.2f}"
        st.success(msg)
        if SEND_TELEGRAM:
            send_telegram_message(msg)

# Show trade log / open position
st.subheader("📄 Trade Log (Paper Trading)")
if st.session_state.trades:
    trades_df = pd.DataFrame(st.session_state.trades)
    st.dataframe(trades_df.sort_values("time", ascending=False).reset_index(drop=True))
else:
    st.write("No trades executed yet.")

# -------------------------
# Backtesting panel
# -------------------------
st.subheader("📉 Simple Backtest (RSI+SMA rule)")

def simple_backtest(df):
    df = df.copy().dropna(subset=["RSI", "SMA_short", "SMA_long"])
    buy_price = None
    trades = []
    for i in range(len(df)):
        r = df.iloc[i]
        # entry rule
        if buy_price is None and r["RSI"] < 30 and r["SMA_short"] > r["SMA_long"]:
            buy_price = r["Close"]
            trades.append({"entry_idx": i, "type": "BUY", "price": buy_price, "time": str(df.index[i])})
        # exit rule
        elif buy_price is not None and r["RSI"] > 70:
            sell_price = r["Close"]
            pnl = (sell_price - buy_price) / buy_price * 100.0
            trades.append({"exit_idx": i, "type": "SELL", "price": sell_price, "time": str(df.index[i]), "pnl_pct": pnl})
            buy_price = None
    # if still holding at end, close at last price
    if buy_price is not None:
        last_price = df["Close"].iloc[-1]
        pnl = (last_price - buy_price) / buy_price * 100.0
        trades.append({"exit_idx": len(df)-1, "type": "SELL_EOD", "price": last_price, "time": str(df.index[-1]), "pnl_pct": pnl})
    return trades

backtest_results = simple_backtest(df)
if backtest_results:
    # extract p&l entries
    pnls = [r["pnl_pct"] for r in backtest_results if r.get("pnl_pct") is not None]
    st.write("Total trades:", len(pnls))
    st.write("Average return (%):", round(float(np.mean(pnls)) if pnls else 0.0, 3))
    st.write("Winning trades:", sum(1 for p in pnls if p > 0), "/", len(pnls))
    if pnls:
        st.bar_chart(pd.Series(pnls))
    st.write("Backtest raw events (latest first):")
    br = pd.DataFrame(backtest_results).sort_values(by="time", ascending=False).reset_index(drop=True)
    st.dataframe(br)
else:
    st.write("No backtest trades found on the selected history.")

# -------------------------
# Manual controls & Export
# -------------------------
st.subheader("Manual Controls & Exports")
colA, colB, colC = st.columns(3)
with colA:
    if st.button("Force BUY (paper)"):
        paper_trade_execute("BUY", current_price)
        st.success(f"Forcibly executed BUY @ {current_price:.2f}")
        if SEND_TELEGRAM:
            send_telegram_message(f"MANUAL TRADE: BUY @ {current_price:.2f}")
with colB:
    if st.button("Force SELL (paper)"):
        paper_trade_execute("SELL", current_price)
        st.success(f"Forcibly executed SELL @ {current_price:.2f}")
        if SEND_TELEGRAM:
            send_telegram_message(f"MANUAL TRADE: SELL @ {current_price:.2f}")
with colC:
    if st.button("Export Trade Log CSV"):
        if st.session_state.trades:
            export_df = pd.DataFrame(st.session_state.trades)
            csv = export_df.to_csv(index=False).encode("utf-8")
            st.download_button("Download CSV", csv, file_name="trade_log.csv", mime="text/csv")
        else:
            st.info("No trades to export.")

st.markdown("---")
st.caption("This app is a demo for educational / paper-trading purposes. Do not use for live trading without adding authentication, rate-limiting, risk checks and broker integration.")
