import streamlit as st
import pandas as pd
import numpy as np
from joblib import load

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Indian Accident Severity Prediction",
    page_icon="🚦",
    layout="centered"
)

# ---------------- LOAD FILES ----------------
model = load("accident_model.pkl")
scaler = load("scaler.pkl")
feature_names = load("feature_names.pkl")  # ✅ FIX

# ---------------- HEADER ----------------
st.markdown(
    """
    <h1 style='text-align:center; color:#ff4b4b;'>🚦 Accident Severity Prediction</h1>
    <p style='text-align:center;'>Indian Road Accident Analysis using Machine Learning</p>
    """,
    unsafe_allow_html=True
)

st.divider()

# ---------------- SIDEBAR ----------------
st.sidebar.header("🧾 Accident Details")

speed = st.sidebar.slider("Vehicle Speed (km/h)", 0, 150, 40)

weather = st.sidebar.selectbox(
    "Weather Condition",
    ["Clear", "Rainy", "Fog"]
)

light = st.sidebar.selectbox(
    "Light Condition",
    ["Daylight", "Night"]
)

road = st.sidebar.selectbox(
    "Road Type",
    ["Highway", "Urban", "Rural"]
)

gender = st.sidebar.selectbox(
    "Victim Gender",
    ["Male", "Female"]
)

age_group = st.sidebar.selectbox(
    "Age Group",
    ["0-14", "14-18", "18-30", "30-45", "45-60", "60+"]
)

# ---------------- CREATE INPUT DF ----------------
input_data = pd.DataFrame(
    np.zeros((1, len(feature_names))),
    columns=feature_names
)

# ---------------- MAP FEATURES ----------------
if "Speed" in input_data.columns:
    input_data["Speed"] = speed

weather_col = f"Weather_{weather}"
if weather_col in input_data.columns:
    input_data[weather_col] = 1

light_col = f"Light_{light}"
if light_col in input_data.columns:
    input_data[light_col] = 1

road_col = f"Road_{road}"
if road_col in input_data.columns:
    input_data[road_col] = 1

age_gender_col = f"{gender}({age_group})"
if age_gender_col in input_data.columns:
    input_data[age_gender_col] = 1

# ---------------- PREDICTION ----------------
st.markdown("### 📊 Prediction Result")

if st.button("🚀 Predict Accident Severity"):
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    if prediction == 0:
        st.success("🟢 Low Severity Accident")
        st.caption("Minor injuries or damage")
    elif prediction == 1:
        st.warning("🟠 Medium Severity Accident")
        st.caption("Moderate injuries")
    else:
        st.error("🔴 High Severity Accident")
        st.caption("Severe or fatal accident")

# ---------------- FOOTER ----------------
st.divider()
st.markdown(
    "<p style='text-align:center; font-size:13px;'>Built with ❤️ using Streamlit & ML</p>",
    unsafe_allow_html=True
)
