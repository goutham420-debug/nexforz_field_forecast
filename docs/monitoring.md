\# Production Monitoring \& Retraining Plan



\## 1. Artifact Hosting Strategy

\- The serialized champion model (`models/champion.joblib`), feature schema (`models/feature\_cols.json`), and fitted `MinMaxScaler` (`models/scaler.joblib`) are lightweight (< 5 MB) and committed directly to the GitHub repository for deterministic loading on Streamlit Community Cloud.



\## 2. Lightweight Prediction Logging

Every inference request executed through the web UI appends a structured record to `logs/predictions.csv`.



\### Sample Log Output

| timestamp\_utc | temperature\_c | humidity\_pct | co2\_ppm | predicted\_yield\_kg |

| :--- | :--- | :--- | :--- | :--- |

| `2026-12-10T14:55:10.124Z` | `22.0` | `88.0` | `920.0` | `17.4215` |

| `2026-12-10T14:56:02.891Z` | `25.5` | `80.0` | `1100.0` | `15.8930` |



\## 3. Data Drift \& Retrain Triggers

\- \*\*Data Drift Trigger:\*\* Retrain if rolling 14-day sensor telemetry shows >15% of inputs falling outside calibrated bounds (Temp: 18–26°C, Humidity: 78–95%, CO₂: <1150 ppm).

\- \*\*Performance Degradation Trigger:\*\* Compare logged predictions against actual harvested weight logs weekly; initiate retraining via `src/tune\_rf.py` if rolling Test MAE exceeds `0.35 kg`.

\- \*\*Scheduled Refresh:\*\* Retrain every 90 days or upon introducing a new mushroom spawn strain or polyhouse HVAC configuration.

