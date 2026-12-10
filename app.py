import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Page setup
st.set_page_config(page_title="Nexforz Yield Forecast", page_icon="🍄", layout="wide")

MODEL_DIR = Path("models")
REPORTS_DIR = Path("reports")

@st.cache_resource
def load_pipeline():
    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    model = joblib.load(MODEL_DIR / "champion.joblib")
    with open(MODEL_DIR / "feature_cols.json", "r") as f:
        feature_cols = json.load(f)
    
    # Load metrics metadata if available
    metrics_path = REPORTS_DIR / "model_comparison.json"
    metrics = {}
    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
            
    return scaler, model, feature_cols, metrics

scaler, model, feature_cols, metrics = load_pipeline()
RAW_COLS = ["temperature_c", "humidity_pct", "co2_ppm", "temp_humid_interaction"]

def predict_yield(temp: float, humidity: float, co2: float) -> float:
    interaction = (temp * humidity) / 100.0
    raw_df = pd.DataFrame([[temp, humidity, co2, interaction]], columns=RAW_COLS)
    scaled_values = scaler.transform(raw_df)
    scaled_df = pd.DataFrame(scaled_values, columns=feature_cols)
    return float(model.predict(scaled_df)[0])

# Header
st.title("🍄 Nexforz Polyhouse Yield Forecaster")
st.markdown("Interactive microclimate simulator to forecast daily mushroom harvest yield (kg).")

# Sidebar Inputs (Day 16 Requirement)
st.sidebar.header("Polyhouse Sensor Controls")
temp_input = st.sidebar.slider("Temperature (°C)", min_value=12.0, max_value=32.0, value=22.0, step=0.5)
humidity_input = st.sidebar.slider("Relative Humidity (%)", min_value=60.0, max_value=100.0, value=88.0, step=1.0)
co2_input = st.sidebar.slider("CO₂ Concentration (ppm)", min_value=400.0, max_value=1500.0, value=920.0, step=10.0)

# Out-of-Range Validation Warnings (Day 16 & 17 Requirement)
if not (18.0 <= temp_input <= 26.0):
    st.warning("⚠️ **Temperature Alert:** Value is outside standard calibration bounds (18°C – 26°C). Forecast reliability may decrease.")
if not (78.0 <= humidity_input <= 95.0):
    st.warning("⚠️ **Humidity Alert:** Value is outside optimal fruiting bounds (78% – 95%). Risk of pinhead desiccation or bacterial blotch.")
if co2_input > 1150.0:
    st.warning("⚠️ **CO₂ Alert:** High CO₂ (>1150 ppm) restricts cap expansion and promotes stem elongation.")

# Main Layout Columns (Day 17 Requirement)
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Forecast Output")
    predicted_kg = predict_yield(temp_input, humidity_input, co2_input)
    st.metric(label="Predicted Daily Harvest", value=f"{predicted_kg:.2f} kg")
    
    st.markdown("---")
    st.markdown("**Current Microclimate Snapshot:**")
    st.write(f"- **Temperature:** {temp_input} °C")
    st.write(f"- **Humidity:** {humidity_input} %")
    st.write(f"- **CO₂ Level:** {co2_input} ppm")
    st.write(f"- **Vapor-Thermal Index:** {(temp_input * humidity_input / 100.0):.2f}")

with col2:
    st.subheader("Humidity Sensitivity Analysis")
    st.caption(f"Predicted yield across humidity levels (65%–98%) holding Temperature at {temp_input}°C and CO₂ at {co2_input} ppm.")
    
    humidity_range = np.linspace(65.0, 98.0, 34)
    yield_curve = [predict_yield(temp_input, h, co2_input) for h in humidity_range]
    
    chart_df = pd.DataFrame({
        "Relative Humidity (%)": humidity_range,
        "Predicted Yield (kg)": yield_curve
    }).set_index("Relative Humidity (%)")
    
    st.line_chart(chart_df)

# Model Metadata & Methodology Expander (Day 17 Requirement)
with st.expander("ℹ️ Model Metadata & Operational Caveats"):
    st.markdown("""
    - **Active Model:** Tuned Ensemble Regressor (`models/champion.joblib`)
    - **Feature Engineering:** Incorporates raw temperature, humidity, CO₂, and a thermal-vapor interaction term scaled via `MinMaxScaler`.
    - **Operational Caveat:** This forecast serves as an advisory planning tool for harvest labor and buyer allocation. It assumes standard substrate flush health and does not account for acute HVAC hardware failures.
    """)
    if "rf_tuned" in metrics:
        rf_stats = metrics["rf_tuned"]
        st.write(f"**Validation Metrics (Hold-out Test Set):** Test MAE = `{rf_stats.get('test_mae')} kg` | Test RMSE = `{rf_stats.get('test_rmse')} kg` | Test R² = `{rf_stats.get('test_r2')}`")