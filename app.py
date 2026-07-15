import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from data_generator import generate_fake_data
from hmm_model import AppUsageHMM

st.set_page_config(page_title="App Usage Predictor", layout="centered")

st.title("📱 Smart App Usage Analyzer & Predictor")

# -------------------------------
# Step 1: Generate Data
# -------------------------------
st.header("1️⃣ Generate Daily App Usage Data")

num_events = st.slider("Number of usage events:", 50, 300, 120)
df = generate_fake_data(num_events)

st.dataframe(df.head())

# -------------------------------
# Step 2: Calculate Most Used App
# -------------------------------
st.header("2️⃣ Usage Analytics")

usage_summary = df.groupby("app_name")["duration"].sum()
most_used_app = usage_summary.idxmax()
most_used_time = usage_summary.max()

st.subheader("📊 Total Usage Time (minutes)")
st.write(usage_summary)

st.success(f"🔥 Most Used App: {most_used_app} ({most_used_time} minutes)")

# Plot usage chart
fig = plt.figure()
usage_summary.plot(kind="bar")
plt.ylabel("Total Minutes")
plt.title("App Usage Duration")
st.pyplot(fig)

# -------------------------------
# Step 3: Train HMM
# -------------------------------
st.header("3️⃣ Train HMM for Next App Prediction")

n_states = st.slider("Number of hidden states:", 2, 5, 3)

model = AppUsageHMM(n_states=n_states)
model.fit(df)

st.success("✅ HMM Model Trained Successfully!")

# -------------------------------
# Step 4: Predict Next App
# -------------------------------
st.header("4️⃣ Predict Next App")

last_app = st.selectbox("Select Last Used App:", df["app_name"].unique())

if st.button("Predict Next App"):
    prediction = model.predict_next_app(last_app)
    st.info(f"🔮 Predicted Next App: {prediction}")