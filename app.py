import streamlit as st
import pandas as pd
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression

#load model and dataset

try:
    model=joblib.load("house_price_model.pkl")
    df=pd.read_csv("house_data.csv")
except:
    st.error("no trained model found ,run trained model first ")
    st.stop()

st.title("house price predictor")
st.write("Predict house prices and update the model with new training data!")

# --- Prediction Section ---
st.subheader("🔮 Predict House Price")

area = st.number_input("Area (sq ft)", 500, 5000, step=100)
bedrooms = st.slider("Bedrooms", 1, 10, 3)
age = st.slider("House Age (years)", 1, 50, 10)

if st.button("Predict Price"):
    features = np.array([[area, bedrooms, age]])
    prediction = model.predict(features)[0]
    st.success(f"Estimated Price: 💰 ${prediction:,.2f}")

# --- Add New Training Data Section ---
st.subheader("➕ Add New Training Data")

with st.form("add_data_form"):
    new_area = st.number_input("New House Area", 500, 5000, step=100)
    new_bedrooms = st.slider("New House Bedrooms", 1, 10, 3, key="bed")
    new_age = st.slider("New House Age", 1, 50, 10, key="age")
    new_price = st.number_input("New House Price", 100000, 2000000, step=5000)
    submitted = st.form_submit_button("Add & Retrain")


if submitted:
    # Append new data
    new_row = {"area": new_area, "bedrooms": new_bedrooms, "age": new_age, "price": new_price}
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    # Retrain model
    model = LinearRegression().fit(df[["area", "bedrooms", "age"]], df["price"])
    joblib.dump(model, "house_price_model.pkl")
    df.to_csv("house_data.csv", index=False)

    st.success("✅ New data added & model retrained!")
    st.write("📊 Updated Training Data:")
    st.dataframe(df.tail())

# --- Extra: Show Dataset ---
st.subheader("📂 Current Training Data")
st.dataframe(df)