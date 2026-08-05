import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

st.set_page_config(
    page_title="Turbofan RUL Predictive Maintenance",
    page_icon="✈️",
    layout="wide",
)

MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "models", "xgboost_rul_model.pkl"
)
FEATURES_PATH = os.path.join(
    os.path.dirname(__file__), "models", "feature_names.pkl"
)
DATA_PATH = os.path.join(os.path.dirname(__file__), "CMaps", "test_FD001.txt")


@st.cache_resource
def load_artifacts():
  model = joblib.load(MODEL_PATH)
  feature_names = joblib.load(FEATURES_PATH)
  return model, feature_names


st.title("✈️ Turbofan Engine Remaining Useful Life (RUL) Predictor")
st.markdown(
    "**Boeing Analytics Machine Learning Demo** | Predictive maintenance system"
    " trained on NASA C-MAPSS jet engine sensor telemetry."
)

if not os.path.exists(MODEL_PATH):
  st.error(
      "Model file not found! Please run `python train.py` first to generate the"
      " trained model."
  )
  st.stop()

model, feature_names = load_artifacts()

# Sidebar
st.sidebar.header("Engine Telemetry Selection")
unit_id = st.sidebar.number_input(
    "Engine Unit ID", min_value=1, max_value=100, value=1
)

# Load test data
COLS = [
    "unit",
    "cycle",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
] + [f"sensor_{i}" for i in range(1, 22)]
test_df = pd.read_csv(DATA_PATH, sep=r"\s+", header=None, names=COLS)
unit_data = test_df[test_df["unit"] == unit_id].copy()

st.sidebar.markdown(f"**Total Observed Cycles:** {unit_data['cycle'].max()}")

# Drop unused constant sensors
DROP_SENSORS = [
    "sensor_1",
    "sensor_5",
    "sensor_6",
    "sensor_10",
    "sensor_16",
    "sensor_18",
    "sensor_19",
]
unit_processed = unit_data.drop(columns=DROP_SENSORS)

# Calculate rolling features
feature_cols = [
    c
    for c in unit_processed.columns
    if c not in ["unit", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
]

for col in feature_cols:
  for window in [5, 10, 20]:
    unit_processed[f"{col}_roll_mean_{window}"] = (
        unit_processed[col].rolling(window, min_periods=1).mean()
    )
    unit_processed[f"{col}_roll_std_{window}"] = (
        unit_processed[col].rolling(window, min_periods=1).std().fillna(0)
    )

# Prepare latest cycle row matching exact training feature names
latest_cycle = unit_processed.iloc[[-1]].copy()

# Add missing op_setting columns if needed by feature_names
for col in feature_names:
  if col not in latest_cycle.columns:
    latest_cycle[col] = 0.0

latest_features = latest_cycle[feature_names]

# Make Prediction
prediction = model.predict(latest_features)[0]

# Metrics UI
col1, col2, col3 = st.columns(3)
col1.metric(label="Engine Unit Selected", value=f"Unit #{unit_id}")
col2.metric(
    label="Current Operating Cycles", value=f"{unit_data['cycle'].max()}"
)
col3.metric(
    label="Estimated Remaining Useful Life (RUL)",
    value=f"{int(prediction)} Cycles",
)

st.divider()

# SHAP Explainability Plot
st.subheader("📊 Model Explainability & Maintenance Diagnostics (SHAP)")
st.caption(
    "Identifies which physical sensors drive the prediction for this specific"
    " engine unit."
)

explainer = shap.TreeExplainer(model)
shap_values = explainer(latest_features)

fig, ax = plt.subplots(figsize=(10, 4))
shap.plots.waterfall(shap_values[0], max_display=8, show=False)
st.pyplot(fig)