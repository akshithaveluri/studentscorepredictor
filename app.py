import streamlit as st
import pickle
import numpy as np

model = pickle.load(open("model.pkl","rb"))

st.title("Student Score Predictor")

hours = st.number_input("Hours Studied")
attendance = st.number_input("Attendance %")
previous = st.number_input("Previous Marks")

if st.button("Predict"):
    prediction = model.predict(
        np.array([[hours,attendance,previous]])
    )

    st.success(f"Predicted Score: {prediction[0]:.2f}")