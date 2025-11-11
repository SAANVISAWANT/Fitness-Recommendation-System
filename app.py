import streamlit as st
import joblib
import numpy as np
from PIL import Image

# Load model and preprocessors
model = joblib.load("workout_predictor_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")

st.set_page_config(layout="wide")

# Inject custom CSS for fonts, hover effects, animations, and full black background
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500&family=Rajdhani:wght@400;700&display=swap');

    html, body, .main, [class^="st"], [data-testid="stAppViewContainer"] {
        font-family: 'Rajdhani', sans-serif !important;
        background-color: #000000 !important;
        color: #FFD700 !important;
    }

    .title-font {
        font-family: 'Orbitron', sans-serif;
        font-size: 3em;
        color: #39FF14;
        text-shadow: 0 0 8px #39FF14;
        animation: fadeInDown 1s ease-in-out;
        text-align: center;
    }

    .sub-font {
        font-size: 1.2em;
        color: #FFD700;
    }

    .prediction-output {
        font-size: 2em;
        font-weight: bold;
        font-family: 'Orbitron', sans-serif;
        color: #FFD700;
        text-shadow: 0 0 5px #FFD700;
        animation: popUp 0.5s ease-in-out;
        padding: 20px;
        background: rgba(255, 255, 255, 0.05);
        border-radius: 15px;
        border: 1px solid #39FF14;
    }

    label, .stSelectbox label, .stSlider label, .stNumberInput label {
        font-family: 'Orbitron', sans-serif !important;
        font-size: 1.1em !important;
        color: #FFD700 !important;
    }

    .stNumberInput input, .stSelectbox div[data-baseweb="select"], .stSlider > div, .stSlider input[type="range"] {
        background-color: #dcdcdc !important;
        color: black !important;
        border: 1px solid #39FF14 !important;
        box-shadow: 0 0 6px #39FF14 !important;
        border-radius: 10px !important;
    }

    .stButton>button {
        background-color: #000;
        color: #39FF14;
        border: 1px solid #39FF14;
        border-radius: 8px;
        padding: 0.5em 2em;
        font-family: 'Orbitron', sans-serif;
        transition: all 0.3s ease;
    }

    .stButton>button:hover {
        background-color: #39FF14 !important;
        color: black !important;
        transform: scale(1.05);
        box-shadow: 0 0 12px #39FF14;
    }

    ul.sub-font li {
        margin: 0.5em 0;
    }

    hr {
        border-color: #39FF14;
    }

    @keyframes fadeInDown {
      0% {opacity: 0; transform: translateY(-20px);}
      100% {opacity: 1; transform: translateY(0);}
    }

    @keyframes popUp {
      0% {opacity: 0; transform: scale(0.8);}
      100% {opacity: 1; transform: scale(1);}
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='title-font'>🏋️ Fitness Recommendation System</h1>", unsafe_allow_html=True)

# Ask fitness goal
fitness_goal = st.selectbox("What's your fitness goal?", ["Lose Weight", "Gain Muscle"], index=0)

col1, col2 = st.columns([1, 1])

with col1:
    age = st.number_input("Age", 15, 100, 25)
    gender = st.selectbox("Gender", ["Male", "Female"])
    height = st.number_input("Height (cm)", 100, 250, 170)
    weight = st.number_input("Weight (kg)", 30, 200, 70)
    bmi = st.number_input("BMI", 10.0, 40.0, 22.0)
    body_fat = st.number_input("Body Fat %", 5.0, 50.0, 18.0)

with col2:
    water_intake = st.slider("Water Intake (litres/day)", 1.0, 6.0, 2.5)
    duration = st.slider("Workout Duration (min/session)", 20, 180, 60)
    frequency = st.slider("Workout Frequency (days/week)", 1, 7, 4)
    steps_per_day = st.number_input("Steps Per Day", 1000, 30000, 7000)
    sleep_hours = st.slider("Sleep Hours Per Day", 4.0, 10.0, 7.0)

if st.button("Predict Workout Type"):
    gender_numeric = 1 if gender == "Male" else 0
    input_data = np.array([[
        age, gender_numeric, weight, height, bmi, body_fat,
        water_intake, duration, frequency, steps_per_day, sleep_hours,
        age / height, weight / height, duration / frequency
    ]])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    workout_type = label_encoder.inverse_transform(prediction)[0]

    st.markdown(f"<div class='prediction-output'>🏆 Recommended Workout Type: {workout_type}</div>", unsafe_allow_html=True)

    # Suggest improvements based on goal
    if fitness_goal == "Lose Weight":
        st.markdown("""
            <ul class='sub-font'>
                <li>💧 Increase water intake to 3.5–4L/day</li>
                <li>🔥 Add high-intensity sessions (e.g., 45–60 min)</li>
                <li>📅 Workout 5–6 days/week</li>
            </ul>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
            <ul class='sub-font'>
                <li>💧 Stay hydrated (3L+ recommended)</li>
                <li>🏋️ Increase session duration (60–90 min)</li>
                <li>📅 Target 4–5 intense training days/week</li>
            </ul>
        """, unsafe_allow_html=True)

# Optional: Footer
st.markdown("""
    <hr style="border: 1px solid #444;">
    <div style='text-align: center; font-size: 0.9em;'>
        Made with 💪 Group 20 TEIT-2 
    </div>
""", unsafe_allow_html=True)