import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Page setup
st.set_page_config(page_title="Gold Price Predictor", page_icon="🪙", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("gold_price_model.joblib")

model = load_model()

st.title("🪙 Gold Futures (GC=F) Price Predictor")
st.write("Enter the daily trading values below to predict the **Close** price using the trained SVR pipeline.")

# Input fields matching the training feature order: High, Low, Open, Volume
col1, col2 = st.columns(2)

with col1:
    high_price = st.number_input("High Price ($)", min_value=0.0, value=1850.0, step=1.0, format="%.2f")
    open_price = st.number_input("Open Price ($)", min_value=0.0, value=1830.0, step=1.0, format="%.2f")

with col2:
    low_price = st.number_input("Low Price ($)", min_value=0.0, value=1820.0, step=1.0, format="%.2f")
    volume = st.number_input("Volume", min_value=0, value=150000, step=100)

if st.button("Predict Close Price", type="primary"):
    if low_price > high_price:
        st.warning("Low price cannot be greater than High price.")
    else:
        # Match exact column order from notebook: High, Low, Open, Volume
        input_data = np.array([[high_price, low_price, open_price, volume]])
        prediction = model.predict(input_data)[0]

        st.success(f"### Predicted Close Price: **${prediction:,.2f}**")
