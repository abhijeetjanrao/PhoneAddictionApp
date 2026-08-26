# app.py
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------
# Load model & scaler
# ---------------------------
# Use paths relative to this project instead of your local Windows path.
BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "models" / "scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open(BASE_DIR / "models" / "logistic_regression_model.pkl", "rb") as f:
    model = pickle.load(f)

# ---------------------------
# Exact column names from training
# ---------------------------
columns = [
    "Age", "Daily_Usage_Hours", "Sleep_Hours", "Academic_Performance",
    "Social_Interactions", "Exercise_Hours", "Anxiety_Level", "Depression_Level",
    "Self_Esteem", "Parental_Control", "Screen_Time_Before_Bed", "Phone_Checks_Per_Day",
    "Apps_Used_Daily", "Time_on_Social_Media", "Time_on_Gaming", "Time_on_Education",
    "Family_Communication", "Weekend_Usage_Hours",
    "Gender_Male", "Gender_Other",
    "Phone_Usage_Purpose_Education", "Phone_Usage_Purpose_Gaming",
    "Phone_Usage_Purpose_Other", "Phone_Usage_Purpose_Social Media"
]

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(
    page_title="Phone Addiction Predictor",
    page_icon="📱",
    layout="centered"
)

st.title("📱 Phone Addiction Risk Prediction")
st.write("Fill in the details below to check if the person is at risk of phone addiction.")

# ---------------------------
# Input fields
# ---------------------------
age = st.number_input("Age", min_value=5, max_value=100, value=18)
daily_usage = st.number_input("Daily Usage Hours", min_value=0, max_value=24, value=5)
sleep_hours = st.number_input("Sleep Hours", min_value=0, max_value=24, value=7)
academic = st.slider("Academic Performance (1=Low, 10=High)", 1, 10, 7)
social_interactions = st.slider("Social Interactions (1=Low, 10=High)", 1, 10, 5)
exercise = st.number_input("Exercise Hours", min_value=0, max_value=10, value=1)
anxiety = st.slider("Anxiety Level (1=Low, 10=High)", 1, 10, 5)
depression = st.slider("Depression Level (1=Low, 10=High)", 1, 10, 5)
self_esteem = st.slider("Self Esteem (1=Low, 10=High)", 1, 10, 5)
parental_control = st.slider("Parental Control (1=Low, 10=High)", 1, 10, 5)
screen_time_bed = st.number_input(
    "Screen Time Before Bed (hours)",
    min_value=0,
    max_value=10,
    value=2
)
phone_checks = st.number_input(
    "Phone Checks Per Day",
    min_value=0,
    max_value=500,
    value=50
)
apps_used = st.number_input(
    "Apps Used Daily",
    min_value=0,
    max_value=50,
    value=10
)
social_media_time = st.number_input(
    "Time on Social Media (hours)",
    min_value=0,
    max_value=24,
    value=3
)
gaming_time = st.number_input(
    "Time on Gaming (hours)",
    min_value=0,
    max_value=24,
    value=2
)
edu_time = st.number_input(
    "Time on Education (hours)",
    min_value=0,
    max_value=24,
    value=2
)
family_comm = st.slider(
    "Family Communication (1=Low, 10=High)",
    1,
    10,
    5
)
weekend_usage = st.number_input(
    "Weekend Usage Hours",
    min_value=0,
    max_value=24,
    value=6
)

# ---------------------------
# Gender
# ---------------------------
gender = st.selectbox(
    "Gender",
    ["Female", "Male", "Other"]
)

gender_male = 1 if gender == "Male" else 0
gender_other = 1 if gender == "Other" else 0

# ---------------------------
# Phone usage purpose
# ---------------------------
purpose = st.multiselect(
    "Phone Usage Purpose",
    ["Education", "Gaming", "Other", "Social Media"]
)

purpose_edu = 1 if "Education" in purpose else 0
purpose_gaming = 1 if "Gaming" in purpose else 0
purpose_other = 1 if "Other" in purpose else 0
purpose_social = 1 if "Social Media" in purpose else 0

# ---------------------------
# Prepare input as DataFrame
# ---------------------------
input_data = pd.DataFrame([[
    age,
    daily_usage,
    sleep_hours,
    academic,
    social_interactions,
    exercise,
    anxiety,
    depression,
    self_esteem,
    parental_control,
    screen_time_bed,
    phone_checks,
    apps_used,
    social_media_time,
    gaming_time,
    edu_time,
    family_comm,
    weekend_usage,
    gender_male,
    gender_other,
    purpose_edu,
    purpose_gaming,
    purpose_other,
    purpose_social
]], columns=columns)

# ---------------------------
# Scale input
# ---------------------------
input_scaled = scaler.transform(input_data)

# ---------------------------
# Predict
# ---------------------------
if st.button("📊 Predict Addiction Risk"):

    prediction = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.error(
            f"⚠️ High Risk of Phone Addiction! Probability: {proba:.2f}"
        )
    else:
        st.success(
            f"✅ Low Risk of Phone Addiction. Probability: {proba:.2f}"
        )
