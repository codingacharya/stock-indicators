import streamlit as st
import pandas as pd
import numpy as np
from kiteconnect import KiteConnect, KiteTicker
import threading
import time

# ========== CONFIG ==========
API_KEY = "your_api_key"
API_SECRET = "your_api_secret"
ACCESS_TOKEN = "your_access_token"
INSTRUMENT_TOKEN = 738561        # RELIANCE example
TRADING_SYMBOL = "RELIANCE"      # Change if needed
QTY = 1
SL_PERCENT = 0.5
TARGET_PERCENT = 1
# ===========================

# Streamlit page setup
st.set_page_config(page_title="NSE Trading Bot", layout="wide")

st.title("📈 NSE Trading Bot — EMA Crossover + SL + Target")
status_placeholder = st.empty()
log_box = st.empty()

# State variables
if "prices" not in st.session_state:
    st.session_state.prices = []

if "holding" not in st.session_state:
    st.session_state.holding = False

if "entry" not in st.session_state:
    st.session_state.entry = 0

if "sl" not in st.session_state:
    st.session_state.sl = 0

if "target" not in st.session_state:
    st.session_state.target = 0

if "running" not in st.session_state:
    st.session_state.running = False

# Initialize Kite API
kite = KiteConnect(api_key=API_KEY)
kite.set_access_token(ACCESS_TOKEN)

# Initialize Ticker
kws = KiteTicker(API_KEY, ACCESS_TOKEN)

# Logging function
def log(msg):
    log_box.write(f"```\n{msg}\n```")

# ========== ORDER FUNCTION ==========
def place_order(txn):
    try:
        order_id = kite.place_order(
            variety="regular",
            exchange="NSE",
            tradingsymbol=TRADING_SYMBOL,
            transaction_type=txn,
            quantity=QTY,
            product="MIS",
            order_type="MARKET"
        )
        log(f"{txn} ORDER PLACED | ID = {order_id}")
    except Exception as e:
        log(f"Order Error: {e}")

# ========== WEBSOCKET CALLBACKS ==========

def on_ticks(ws, ticks):
    if len(ticks) == 0:
        return

    ltp = ticks[0]["last_price"]
    st.session_state.prices.append(ltp)

    # Keep memory small
    if len(st.session_state.prices) > 200:
        st.session_state.prices.pop(0)

    if len(st.session_state.prices) < 25:
        return

    df = pd.Series(st.session_state.prices)
    ema9 = df.ewm(span=9, adjust=False).mean().iloc[-1]
    ema21 = df.ewm(span=21, adjust=False).mean().iloc[-1]

    # Update UI
    status_placeholder.markdown(
        f"""
        ### 📊 Live Market Data  
        - **LTP:** {ltp}  
        - **EMA9:** {ema9:.2f}  
        - **EMA21:** {ema21:.2f}  
        - **Holding:** {st.session_state.holding}  
        - **Entry:** {st.session_state.entry}  
        - **SL:** {st.session_state.sl}  
        - **Target:** {st.session_state.target}
        """
    )

    # ========= BUY LOGIC =========
    if not st.session_state.holding and ema9 > ema21:
        log("SIGNAL: BUY")
        place_order("BUY")

        st.session_state.holding = True
        st.session_state.entry = ltp
        st.session_state.sl = ltp * (1 - SL_PERCENT / 100)
        st.session_state.target = ltp * (1 + TARGET_PERCENT / 100)

        log(f"ENTRY={ltp} | SL={st.session_state.sl} | TARGET={st.session_state.target}")

    # ========= SELL LOGIC =========
    elif st.session_state.holding and ema9 < ema21:
        log("SIGNAL: SELL")
        place_order("SELL")
        st.session_state.holding = False

    # ========= SL/TARGET =========
    if st.session_state.holding:
        if ltp <= st.session_state.sl:
            log("STOPLOSS HIT — EXITING")
            place_order("SELL")
            st.session_state.holding = False

        elif ltp >= st.session_state.target:
            log("TARGET HIT — EXITING")
            place_order("SELL")
            st.session_state.holding = False


def on_connect(ws, response):
    log("Connected to WebSocket")
    ws.subscribe([INSTRUMENT_TOKEN])
    ws.set_mode(ws.MODE_FULL, [INSTRUMENT_TOKEN])


def on_close(ws, code, reason):
    log(f"WebSocket Closed: {reason}")


# ========== RUN TICKER THREAD ==========

def run_bot():
    kws.on_ticks = on_ticks
    kws.on_connect = on_connect
    kws.on_close = on_close
    kws.connect()


# ========== STREAMLIT BUTTONS ==========

col1, col2 = st.columns(2)

with col1:
    if st.button("🚀 Start Trading Bot"):
        if not st.session_state.running:
            st.session_state.running = True
            threading.Thread(target=run_bot, daemon=True).start()
            log("Bot Started...")

with col2:
    if st.button("🛑 Stop Bot"):
        st.session_state.running = False
        log("Bot Stopped (Note: WebSocket auto-closes on Streamlit rerun)")
