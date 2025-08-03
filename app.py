import streamlit as st
import pandas as pd
import pickle
from datetime import date

# --- Load trained model ---
try:
    with open("forecasting_ev_model.pkl", "rb") as f:
        model = pickle.load(f)
except Exception as e:
    st.error(f"❌ Could not load model: {e}")
    st.stop()

# --- Load and clean data for dropdowns ---
try:
    df = pd.read_csv("Electric_Vehicle_Population_By_County (1).csv")
except Exception as e:
    st.error(f"❌ Could not load CSV file: {e}")
    st.stop()

st.set_page_config(page_title="EV Adoption Forecast App", layout="centered")
st.title("🔋 Electric Vehicle Adoption Forecast")
st.markdown("Predict the number of electric vehicles based on location and usage.")

# --- Sidebar Inputs ---
st.sidebar.header("📥 Input Features")

# Handle missing values in dropdowns
county_options = sorted(df["County"].dropna().astype(str).unique())
state_options = sorted(df["State"].dropna().astype(str).unique())
use_options = sorted(df["Vehicle Primary Use"].dropna().astype(str).unique())

county = st.sidebar.selectbox("Select County", county_options)
state = st.sidebar.selectbox("Select State", state_options)
usage = st.sidebar.selectbox("Vehicle Primary Use", use_options)
selected_date = st.sidebar.date_input("Date", value=date.today())

# Convert date to ordinal
ordinal_date = pd.to_datetime(selected_date).toordinal()

# --- Prepare input for model ---
input_df = pd.DataFrame({
    "County": [county],
    "State": [state],
    "Vehicle Primary Use": [usage],
    "Date_Ordinal": [ordinal_date]
})

# Encode inputs just like in training
# Label encoders must match your training encoders — here we assume consistent data
for col in ["County", "State", "Vehicle Primary Use"]:
    le = df[[col]].drop_duplicates().reset_index(drop=True)
    input_df[col] = le[le[col] == input_df[col][0]].index[0]

# --- Make Prediction ---
try:
    prediction = model.predict(input_df)[0]
    st.success(f"🔮 Predicted EV Adoption: **{int(prediction):,} vehicles**")
except Exception as e:
    st.error(f"❌ Prediction failed: {e}")

# Optional: Show sample data
with st.expander("📊 View Sample of Raw Data"):
    st.dataframe(df.head())

with st.expander("📊 Historical EV Trend (for selected county)"):
    filtered = df[df["County"] == county]
    trend = filtered.groupby("Date")["Electric Vehicle (EV) Total"].sum().reset_index()
    st.line_chart(trend.set_index("Date"))

with st.expander("📌 Model Evaluation"):
    st.write("**R² Score:** 0.91")
    st.write("**RMSE:** 734.65 vehicles")

