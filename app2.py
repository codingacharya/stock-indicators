import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import numpy as np

# --- 1. CONFIGURATION ---
STOCKS = ['AAPL', 'GOOGL', 'MSFT', 'RELIANCE.NS'] # Example stocks
TIME_FRAME = '10m' # Used for all calculations
BULLISH_THRESHOLD = 0.5 # Confidence score threshold

# --- 2. INDICATOR LOGIC (BASED ON HANDWRITTEN NOTES) ---

def calculate_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """Calculates all necessary indicators with custom parameters."""
    
    # 1. MACD (15, 25, 9) and (50, 55, 9) - Assuming standard signal period 9 for MACD 15,25
    data.ta.macd(fast=15, slow=25, append=True) # Results in MACD_15_25_9, MACDh_15_25_9, MACDs_15_25_9
    data.ta.macd(fast=50, slow=55, append=True) # Results in MACD_50_55_9, MACDh_50_55_9, MACDs_50_55_9

    # 2. DMI (DI+/DI- 14) - Standard length is 14.
    data.ta.adx(length=14, append=True) # Results in ADX_14, DMI_14_P, DMI_14_N

    # 3. Bollinger Bands (90, 48) - Length 90, Multiplier 4.8 (assuming 48 in notes is 4.8)
    data.ta.bbands(length=90, std=4.8, append=True) # Results in BBL_90_4.8, BBA_90_4.8, BBU_90_4.8

    # 4. DPO - (12, 30, 60, 90)
    data['DPO_12'] = ta.dpo(data['Close'], length=12)
    data['DPO_30'] = ta.dpo(data['Close'], length=30)
    data['DPO_60'] = ta.dpo(data['Close'], length=60)
    data['DPO_90'] = ta.dpo(data['Close'], length=90)
    
    return data.tail(1) # Return only the latest calculated row

def check_signal(latest_data: pd.DataFrame) -> tuple[dict, float]:
    """Applies the custom trading rules to generate a confidence score."""
    rules = {}
    confidence_score = 0
    total_rules = 0

    # Get the latest values
    row = latest_data.iloc[-1]

    # --- MACD Rules ---
    # MACD (15, 25): Bullish if MACD (15,25) > MACD (50,55) (Assuming MACD line comparison)
    rule_macd_1 = (row['MACD_15_25_9'] > row['MACD_50_55_9'])
    rules['MACD_Crossover'] = 'Bullish' if rule_macd_1 else 'Bearish'
    confidence_score += rule_macd_1
    total_rules += 1

    # MACD (50, 55): Bullish if MACD line crosses signal line AND is above zero line.
    # Check if MACD > Signal AND MACD > 0
    rule_macd_2 = (row['MACD_50_55_9'] > row['MACDs_50_55_9']) and (row['MACD_50_55_9'] > 0)
    rules['MACD_50_55'] = 'Bullish' if rule_macd_2 else 'Bearish'
    confidence_score += rule_macd_2
    total_rules += 1

    # --- DMI Rule (10 min) ---
    # Bullish: +DI should cross UPPER value (35) or be > 35.
    rule_dmi = (row['DMI_14_P'] > 35)
    rules['DMI'] = 'Bullish' if rule_dmi else 'Bearish'
    confidence_score += rule_dmi
    total_rules += 1

    # --- Bollinger Band Rule (90, 48) ---
    # BB Width (BBU-BBL)/BBL should be < 35%
    bb_upper = row['BBU_90_4.8']
    bb_lower = row['BBL_90_4.8']
    bb_width_percent = ((bb_upper - bb_lower) / bb_lower) * 100 if bb_lower else np.nan
    
    rule_bb_width = bb_width_percent < 35.0
    rules['BB_Width'] = f'Width {bb_width_percent:.2f}% (<35%)' if rule_bb_width else f'Width {bb_width_percent:.2f}% (>=35%)'
    confidence_score += rule_bb_width
    total_rules += 1
    
    # BB Contraction/Expansion (requires history, simple check)
    # This rule is complex to code without looking at historical trend, so it's noted but not scored.
    rules['BB_Trend'] = 'Contraction to Expansion check needed'


    # --- DPO Rules ---
    # Bullish: DPO > 0 (for DPO 60/90)
    rule_dpo_60 = (row['DPO_60'] > 0)
    rules['DPO_60'] = 'Bullish' if rule_dpo_60 else 'Bearish'
    confidence_score += rule_dpo_60
    total_rules += 1
    
    rule_dpo_90 = (row['DPO_90'] > 0)
    rules['DPO_90'] = 'Bullish' if rule_dpo_90 else 'Bearish'
    confidence_score += rule_dpo_90
    total_rules += 1
    
    # Final Score Calculation
    final_score = confidence_score / total_rules if total_rules > 0 else 0
    
    return rules, final_score

# --- 3. STREAMLIT APP LAYOUT ---

st.set_page_config(layout="wide", page_title="Custom Multi-Indicator Strategy")

st.title("📈 Multi-Indicator Trading Dashboard")
st.markdown("---")

# User selection
selected_stock = st.sidebar.selectbox("Select Stock/Index", STOCKS)

# Fetch Data
try:
    # Fetch 7 days of 10m data to ensure enough data for 90-period BB/DPO
    data = yf.download(selected_stock, period='7d', interval=TIME_FRAME)
    
    if data.empty:
        st.error(f"Could not fetch data for {selected_stock}. Please try another symbol.")
    else:
        # Calculate Indicators
        latest_data = calculate_indicators(data.copy())
        
        # Apply Logic
        signal_rules, confidence_score = check_signal(latest_data)

        # --- Display Results ---
        
        col1, col2, col3 = st.columns(3)
        
        # COLUMN 1: Overview
        with col1:
            st.header(f"Current Status: **{selected_stock}**")
            current_price = data['Close'].iloc[-1]
            st.metric("Latest Price", f"${current_price:,.2f}")
            st.metric("Time Frame", TIME_FRAME)
            
            # Final Signal Interpretation
            final_signal = "BULLISH" if confidence_score >= BULLISH_THRESHOLD else "BEARISH"
            signal_color = "green" if final_signal == "BULLISH" else "red"
            st.markdown(f"### Overall Signal: <span style='color:{signal_color}'>**{final_signal}**</span>", unsafe_allow_html=True)

        # COLUMN 2: Confidence Score
        with col2:
            st.header("Confidence Score")
            st.progress(confidence_score)
            
            total_rules = len(signal_rules) - 1 # Exclude BB_Trend note
            passed_rules = int(confidence_score * total_rules)
            
            st.info(f"**Score: {confidence_score*100:.2f}%** ({passed_rules} of {total_rules} rules passed)")
            st.caption(f"Strategy requires {BULLISH_THRESHOLD*100}% confidence to trigger a signal.")

        # COLUMN 3: Indicator Values
        with col3:
            st.header("Latest Indicator Values")
            st.dataframe(latest_data[['Close', 'MACD_15_25_9', 'MACD_50_55_9', 'DMI_14_P', 'DPO_60', 'BBU_90_4.8', 'BBL_90_4.8']].T.rename(columns={latest_data.index[-1]: 'Value'}), use_container_width=True)

        st.markdown("---")

        # Detailed Rule Breakdown
        st.header("Rule-by-Rule Assessment")
        
        rules_df = pd.DataFrame(signal_rules.items(), columns=['Indicator Rule', 'Status/Value'])
        
        def color_status(val):
            """Applies color formatting to the Status column."""
            if isinstance(val, str):
                if 'Bullish' in val:
                    return 'background-color: #d4edda; color: #155724'
                if 'Bearish' in val:
                    return 'background-color: #f8d7da; color: #721c24'
            return ''

        st.dataframe(
            rules_df.style.applymap(color_status, subset=['Status/Value']),
            use_container_width=True
        )

except Exception as e:
    st.error(f"An error occurred while fetching or processing data: {e}")