import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

model,feature = joblib.load("model/iris_ensemble_model.pkl")
st.title("🌸 Iris Species Prediction")

st.sidebar.header("Enter Flower Measurements")

SepalLengthCm = st.sidebar.slider("Sepal Length (cm)", 4.0, 8.0, 5.8)
SepalWidthCm = st.sidebar.slider("Sepal Width (cm)", 2.0, 4.5, 3.0)
PetalLengthCm = st.sidebar.slider("Petal Length (cm)", 1.0, 7.0, 4.3)
PetalWidthCm = st.sidebar.slider("Petal Width (cm)", 0.1, 2.5, 1.3)

input_df = pd.DataFrame({
    "SepalLengthCm": [SepalLengthCm],
    "SepalWidthCm": [SepalWidthCm],
    "PetalLengthCm": [PetalLengthCm],
    "PetalWidthCm": [PetalWidthCm]
})

st.subheader("User Input Data")
st.write(input_df)

prediction = model.predict(input_df)
st.subheader("Prediction Result")
st.success(f"Predicted Species: {prediction[0]} 🌺")