import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Load Model + Features
# -----------------------------
model = joblib.load("xgboost_groundwater.pkl")
features = joblib.load("xgb_features.pkl")

st.title("💧 Groundwater Level Prediction (XGBoost GPU)")
st.write("Predict groundwater levels using State & District inputs")

# -----------------------------
# Load Dataset (for dropdown values)
# -----------------------------
df = pd.read_csv("CGWB_data_wide.csv")

# Get unique states & districts
states = sorted(df["STATE"].unique())

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("Input Parameters")

# Select State
selected_state = st.sidebar.selectbox("Select State", states)

# Filter districts based on state
districts = sorted(df[df["STATE"] == selected_state]["DISTRICT"].unique())

# Select District
selected_district = st.sidebar.selectbox("Select District", districts)

# Month and Year inputs
month = st.sidebar.selectbox(
    "Month",
    ["Jan","Feb","Mar","Apr","May","Jun",
     "Jul","Aug","Sep","Oct","Nov","Dec"]
)

year = st.sidebar.slider("Year", 1996, 2017, 2015)

month_map = {
    "Jan":1,"Feb":2,"Mar":3,"Apr":4,
    "May":5,"Jun":6,"Jul":7,"Aug":8,
    "Sep":9,"Oct":10,"Nov":11,"Dec":12
}
month_num = month_map[month]

# -----------------------------
# Create Input DataFrame
# -----------------------------
# Start with base numeric inputs
input_data = pd.DataFrame([[month_num, year]],
                          columns=["Month", "Year"])

# Add all missing feature columns as 0
for col in features:
    if col not in input_data.columns:
        input_data[col] = 0

# -----------------------------
# Set Selected State & District Dummy = 1
# -----------------------------
state_col = f"STATE_{selected_state}"
district_col = f"DISTRICT_{selected_district}"

if state_col in input_data.columns:
    input_data[state_col] = 1

if district_col in input_data.columns:
    input_data[district_col] = 1

# Ensure correct column order
input_data = input_data[features]

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Groundwater Level"):
    prediction = model.predict(input_data)[0]

    st.success(
        f"✅ Predicted Groundwater Level in {selected_district}, "
        f"{selected_state}: **{prediction:.2f} meters**"
    )

    st.info("Lower value means groundwater is closer to surface.")
