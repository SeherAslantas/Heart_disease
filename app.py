
import streamlit as st
import pandas as pd
import joblib

# Modeli yükle
model = joblib.load("heart_disease_decision_tree.pkl")

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

st.title("❤️ Heart Disease Prediction")
st.write("Enter the patient's information to predict heart disease.")

st.divider()

# Kullanıcı girişleri
age = st.number_input("Age", 1, 100, 52)
sex = st.selectbox("Sex (0: Female, 1: Male)", [0, 1])
cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure", 50, 250, 125)
chol = st.number_input("Cholesterol", 50, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar (fbs)", [0, 1])
restecg = st.selectbox("Resting ECG (restecg)", [0, 1, 2])
thalach = st.number_input("Maximum Heart Rate (thalach)", 50, 250, 150)
exang = st.selectbox("Exercise Induced Angina (exang)", [0, 1])
oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
slope = st.selectbox("Slope", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3, 4])
thal = st.selectbox("Thal", [0, 1, 2, 3])

# Tahmin
if st.button("Predict", use_container_width=True):

    input_data = pd.DataFrame([[
        age, sex, cp, trestbps, chol, fbs,
        restecg, thalach, exang, oldpeak,
        slope, ca, thal
    ]], columns=[
        "age", "sex", "cp", "trestbps", "chol",
        "fbs", "restecg", "thalach", "exang",
        "oldpeak", "slope", "ca", "thal"
    ])

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("Prediction: Heart Disease Detected")
    else:
        st.success("Prediction: No Heart Disease Detected")

    st.caption("Educational demonstration only. Not a medical diagnosis.")
