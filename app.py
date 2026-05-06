import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("model.pkl", "rb"))
state_enc = pickle.load(open("state_encoder.pkl", "rb"))
crop_enc = pickle.load(open("crop_encoder.pkl", "rb"))
season_enc = pickle.load(open("season_encoder.pkl", "rb"))

st.title("🌾 Crop Yield Prediction System")

# Inputs
state = st.text_input("Enter State")
crop = st.text_input("Enter Crop")
season = st.text_input("Enter Season")
area = st.number_input("Enter Area")

if st.button("Predict Yield"):
    try:
        state_val = state_enc.transform([state])[0]
        crop_val = crop_enc.transform([crop])[0]
        season_val = season_enc.transform([season])[0]

        input_data = np.array([[state_val, crop_val, season_val, area]])

        prediction = model.predict(input_data)

        st.success(f"Predicted Yield: {prediction[0]:.2f}")

    except:
        st.error("Invalid input! Please enter correct values.")