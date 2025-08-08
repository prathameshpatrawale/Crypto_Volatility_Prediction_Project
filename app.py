import streamlit as st
import numpy as np
import joblib

# Load the trained pipeline
pipeline = joblib.load('rf_volatility_pipeline.pkl')

st.title("Crypto Volatility Predictor")

# Input fields for normalized features (assumes normalization 0-1)
close_val = st.number_input("Close Price (normalized 0-1)", min_value=0.0, max_value=1.0, value=0.5)
ma7_val = st.number_input("7-Day Moving Average (normalized 0-1)", min_value=0.0, max_value=1.0, value=0.5)
ma21_val = st.number_input("21-Day Moving Average (normalized 0-1)", min_value=0.0, max_value=1.0, value=0.5)
liquidity_val = st.number_input("Liquidity (normalized 0-1)", min_value=0.0, max_value=1.0, value=0.5)

if st.button("Predict Next-Day Volatility"):
    features = np.array([[close_val, ma7_val, ma21_val, liquidity_val]])
    pred_volatility = pipeline.predict(features)[0]
    st.write(f"Predicted Next-Day Volatility: {pred_volatility:.5f}")
