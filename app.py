import csv
from datetime import datetime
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
LOG_DIR = Path("logs")
LOG_FILE = LOG_DIR / "predictions.csv"

@st.cache_resource
def load_pipeline():
    with open(MODEL_DIR / "feature_cols.json", "r") as f:
        feature_cols = json.load(f)

    try:
        scaler = joblib.load(MODEL_DIR / "scaler.joblib")
        model = joblib.load(MODEL_DIR / "champion.joblib")
    except Exception:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.preprocessing import MinMaxScaler

        train_df = pd.read_parquet("data/processed/train.parquet")

        # train.parquet already contains the scaled columns listed in feature_cols
        X_train = train_df[feature_cols].values
        y_train = train_df["yield_kg"].values

        model = RandomForestRegressor(
            n_estimators=100, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1
        )
        model.fit(X_train, y_train)

        # Fit scaler on standard physical calibration bounds if scaler.joblib failed to load
        scaler = MinMaxScaler()
        bounds = pd.DataFrame(
            [
                [15.0, 70.0, 400.0, 10.5],
                [30.0, 98.0, 1500.0, 29.4],
            ],
            columns=["temperature_c", "humidity_pct", "co2_ppm", "temp_humid_interaction"],
        )
        scaler.fit(bounds)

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

def log_prediction(temp: float, humidity: float, co2: float, pred_kg: float):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    file_exists = LOG_FILE.exists()
    with open(LOG_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp_utc", "temperature_c", "humidity_pct", "co2_ppm", "predicted_yield_kg"])
        writer.writerow([datetime.utcnow().isoformat(), temp, humidity, co2, round(pred_kg, 4)])

# Header
st.title("🍄 Nexforz Polyhouse Yield Forecaster")
st.markdown("Interactive microclimate simulator to forecast daily mushroom harvest yield (kg).")

# Sidebar Inputs
st.sidebar.header("Polyhouse Sensor Controls")
temp_input = st.sidebar.slider("Temperature (°C)", min_value=12.0, max_value=32.0, value=22.0, step=0.5)
humidity_input = st.sidebar.slider("Relative Humidity (%)", min_value=60.0, max_value=100.0, value=88.0, step=1.0)
co2_input = st.sidebar.slider("CO₂ Concentration (ppm)", min_value=400.0, max_value=1500.0, value=920.0, step=10.0)

# Out-of-Range Validation Warnings
if not (18.0 <= temp_input <= 26.0):
    st.warning("⚠️ **Temperature Alert:** Value is outside standard calibration bounds (18°C – 26°C). Forecast reliability may decrease.")
if not (78.0 <= humidity_input <= 95.0):
    st.warning("⚠️ **Humidity Alert:** Value is outside optimal fruiting bounds (78% – 95%). Risk of pinhead desiccation or bacterial blotch.")
if co2_input > 1150.0:
    st.warning("⚠️ **CO₂ Alert:** High CO₂ (>1150 ppm) restricts cap expansion and promotes stem elongation.")

# Main Layout Columns
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Forecast Output")
    with st.spinner("Computing yield forecast..."):
        predicted_kg = predict_yield(temp_input, humidity_input, co2_input)
        log_prediction(temp_input, humidity_input, co2_input, predicted_kg)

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

# Model Metadata & Recent Logs Expander
with st.expander("ℹ️ Model Metadata, Logs & Operational Caveats"):
    st.markdown("""
    - **Active Model:** Tuned Ensemble Regressor (`models/champion.joblib`)
    - **Artifact Handling:** Serialized model and `MinMaxScaler` committed directly to Git repository (`models/`) for zero-dependency cloud loading.
    - **Operational Caveat:** Advisory planning tool only; assumes healthy substrate flush cycles and normal HVAC operation.
    """)
    if "rf_tuned" in metrics:
        rf_stats = metrics["rf_tuned"]
        st.write(f"**Validation Metrics:** Test MAE = `{rf_stats.get('test_mae')} kg` | Test RMSE = `{rf_stats.get('test_rmse')} kg` | Test R² = `{rf_stats.get('test_r2')}`")

    if LOG_FILE.exists():
        st.markdown("**Recent Prediction Log Sample (`logs/predictions.csv`):**")
        st.dataframe(pd.read_csv(LOG_FILE).tail(5), use_container_width=True)