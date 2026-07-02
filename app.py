import streamlit as st
import pickle
import pandas as pd

# -----------------------
# Load Model
# -----------------------
with open("model_Ridge", "rb") as f:
    model = pickle.load(f)

# -----------------------
# Page Configuration
# -----------------------
st.set_page_config(
    page_title="Lung Capacity Prediction",
    page_icon="🫁",
    layout="centered"
)

st.title("🫁 Lung Capacity Prediction")
st.write("Enter the patient's details below.")

st.divider()

# -----------------------
# User Inputs
# -----------------------
Age = st.number_input("Age", min_value=3, max_value=30, value=10)

Height = st.number_input("Height (inches)", min_value=40.0, max_value=80.0, value=60.0)

Smoke = st.selectbox("Smoke", ["No", "Yes"])

Gender = st.selectbox("Gender", ["Female", "Male"])

# -----------------------
# Create Input Data
# -----------------------
input_df = pd.DataFrame({
    "Age":[Age],
    "Height":[Height],
    "Smoke":[Smoke],
    "Gender":[Gender]
})

# Same preprocessing as notebook
input_df = pd.get_dummies(input_df, drop_first=True)

# Ensure expected columns exist
expected_columns = [
    "Age",
    "Height",
    "Smoke_Yes",
    "Gender_Male"
]

for col in expected_columns:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[expected_columns]

# -----------------------
# Prediction
# -----------------------
if st.button("Predict Lung Capacity"):

    prediction = model.predict(input_df)

    st.success(f"🫁 Predicted Lung Capacity : {prediction[0]:.2f}")
