#XGBoost GPU WORKING CODE
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib

from xgboost import XGBRegressor

# -----------------------------
# Load Dataset
# -----------------------------
file_path = "CGWB_data_wide.csv"
df = pd.read_csv(file_path)

print("Dataset Shape:", df.shape)

# -----------------------------
# Convert Wide → Long Format
# -----------------------------
date_cols = df.columns[7:]

df_long = df.melt(
    id_vars=["STATE", "DISTRICT", "LAT", "LON", "SITE_TYPE", "WLCODE"],
    value_vars=date_cols,
    var_name="Date",
    value_name="Groundwater_Level"
)

df_long.dropna(inplace=True)

print("Long Dataset Shape:", df_long.shape)

# -----------------------------
# Feature Engineering
# -----------------------------
df_long["Month"] = df_long["Date"].str.split().str[0]
df_long["Year"] = df_long["Date"].str.split().str[1].astype(int)

month_map = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4,
    "May": 5, "Jun": 6, "Jul": 7, "Aug": 8,
    "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12
}
df_long["Month"] = df_long["Month"].map(month_map)

# Encode categorical variables
df_long = pd.get_dummies(df_long, columns=["STATE", "DISTRICT", "SITE_TYPE"])

# -----------------------------
# Prepare Data
# -----------------------------
X = df_long.drop(["Date", "Groundwater_Level", "WLCODE"], axis=1)
y = df_long["Groundwater_Level"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Train XGBoost Model (GPU)
# -----------------------------
model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",      # Use 'hist' for newer XGBoost versions
    device="cuda",           # Explicitly tell it to use the GPU
    random_state=42
)

print("\nTraining XGBoost on GPU...")
model.fit(X_train, y_train)

# -----------------------------
# Evaluation
# -----------------------------
y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nXGBoost Performance:")
print("RMSE:", rmse)
print("R² Score:", r2)


joblib.dump(model, "xgboost_groundwater.pkl")
joblib.dump(X.columns, "xgb_features.pkl")

print("\n✅ XGBoost Model Saved Successfully!")
