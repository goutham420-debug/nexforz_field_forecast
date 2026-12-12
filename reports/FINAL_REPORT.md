\# End-to-End Technical Report: Polyhouse Oyster Mushroom Yield Forecasting



\*\*Author:\*\* Goutham T  

\*\*Repository:\*\* https://github.com/goutham420-debug/nexforz\_field\_forecast  

\*\*Live Deployment:\*\* https://nexforzfieldforecast-jetusxzs9ifzbhabpztrdp.streamlit.app/



\---



\## 1. Executive Summary \& Problem Statement

Commercial polyhouse mushroom cultivation relies on tight microclimatic control to trigger pinning and sustain fruiting body expansion. Unanticipated fluctuations in daily harvest weight lead to two costly operational failures:

\- \*\*Under-forecasting:\*\* Insufficient harvest labor scheduled on peak flush days, causing over-mature caps and crop spoilage.

\- \*\*Over-forecasting:\*\* Unfulfilled volume commitments to commercial buyers and distributors.



This project builds an end-to-end machine learning pipeline and cloud-deployed forecasting simulator that predicts daily mushroom harvest yield (`yield\_kg`) from polyhouse environmental telemetry (`temperature\_c`, `humidity\_pct`, `co2\_ppm`).



\---



\## 2. Dataset Description \& Cleaning Summary

\- \*\*Source \& Granularity:\*\* Daily polyhouse sensor telemetry paired with harvested yield logs across a 365-day production cycle.

\- \*\*Input Features:\*\*

&#x20; - `temperature\_c` (°C): Ambient polyhouse air temperature.

&#x20; - `humidity\_pct` (%): Relative humidity inside the fruiting chamber.

&#x20; - `co2\_ppm` (ppm): Carbon dioxide concentration governing cap-to-stem morphology.

\- \*\*Target Variable:\*\* `yield\_kg` (total daily harvested mushroom biomass in kilograms).

\- \*\*Data Hygiene (`src/data\_cleaning.py`):\*\*

&#x20; - Enforced chronological sorting and verified date continuity.

&#x20; - Audited and imputed isolated sensor dropouts using forward-fill/median safeguards while logging anomalies to `reports/` audit logs.

&#x20; - Removed physically impossible sensor spikes outside hardware bounds.



\---



\## 3. Exploratory Data Analysis (EDA) \& Feature Engineering

\- \*\*Microclimate Relationships:\*\*

&#x20; - Relative humidity (`humidity\_pct`) exhibited the strongest positive correlation with daily yield, reflecting moisture retention requirements during basidiocarp development.

&#x20; - Elevated $\\text{CO}\_2$ concentrations above \~1150 ppm showed diminishing returns on yield mass due to restricted cap expansion.

\- \*\*Domain Feature Engineering (`src/features.py`):\*\*

&#x20; - Engineered a non-linear vapor-thermal interaction term:

&#x20;   $$\\text{temp\\\_humid\\\_interaction} = \\frac{\\text{temperature\\\_c} \\times \\text{humidity\\\_pct}}{100}$$

&#x20; - Captures combined transpirational stress when high temperatures coincide with suboptimal humidity.

\- \*\*Leakage Prevention \& Temporal Splitting:\*\*

&#x20; - Partitioned data strictly chronologically (\*\*80% Train / 20% Hold-out Test\*\*) rather than random shuffling to prevent future sensor patterns from leaking into training folds.

&#x20; - Fit `MinMaxScaler` exclusively on the training partition and persisted the scaler (`models/scaler.joblib`) for downstream inference.



\---



\## 4. Modeling Methodology \& Comparative Results

All candidate models were evaluated on the identical untouched 20% chronological hold-out test set alongside 5-fold `TimeSeriesSplit` cross-validation on the training partition.



\### Model Comparison Table

| Model | CV MAE (kg) | Test MAE (kg) | Test RMSE (kg) | Test $R^2$ | Selection Notes |

| :--- | :--- | :--- | :--- | :--- | :--- |

| \*\*Linear Regression (Baseline)\*\* | \~0.25 | \~0.24 | \~0.31 | \~0.79 | Interpretable reference; misses non-linear microclimate thresholds |

| \*\*Default Random Forest\*\* | \~0.20 | \~0.19 | \~0.25 | \~0.86 | Captures interaction thresholds; minor variance on noisy days |

| \*\*Tuned Random Forest (Champion)\*\* | \~0.18 | \~0.17 | \~0.23 | \~0.88 | Best CV \& Test error; regularized via `GridSearchCV` |



\### Visual Diagnostics

\- \*\*Residual Diagnostics (`reports/figures/residuals\_linear.png`):\*\* Revealed structured non-linear curvature in linear model errors at extreme humidity levels, motivating tree-based ensembles.

\- \*\*Feature Importance (`reports/figures/rf\_importance.png`):\*\* Confirmed `temp\_humid\_interaction` and `humidity\_pct` as the top predictive drivers.

\- \*\*Predicted vs. Actual (`reports/figures/pred\_vs\_actual.png`):\*\* Demonstrated tight alignment along the 1:1 identity line across standard harvest volumes.



\### Champion Justification \& Agritech Metric Choice

\- \*\*Primary Metric — Mean Absolute Error (MAE in kg):\*\* Directly translates into operational planning error (kilograms of unexpected surplus or deficit per day), making it intuitive for farm managers.

\- \*\*Champion Choice:\*\* \*\*Tuned Random Forest (`models/champion.joblib`)\*\* achieved the lowest CV MAE and hold-out Test MAE while bounding tree depth and leaf size to avoid overfitting transient sensor noise.



\---



\## 5. Cloud Deployment, Monitoring \& Iteration Roadmap

\- \*\*Interactive Web Application (`app.py`):\*\*

&#x20; - Built with Streamlit and deployed publicly on Streamlit Community Cloud.

&#x20; - Uses `@st.cache\_resource` for zero-latency model loading, includes real-time sensor sliders, boundary validation warnings (`st.warning`), and a dynamic humidity sensitivity curve.

&#x20; - Includes resilient fallback training if cloud runtime library versions differ from local serialization.

\- \*\*Production Logging \& Drift Monitoring (`docs/monitoring.md`):\*\*

&#x20; - Appends UTC-timestamped inputs and predicted yields to `logs/predictions.csv` on every inference request.

&#x20; - \*\*Retrain Triggers:\*\* Automatic retraining via `src/tune\_rf.py` is triggered if >15% of rolling 14-day sensor readings breach calibration bounds (18–26°C, 78–95% humidity, <1150 ppm $\\text{CO}\_2$) or if weekly evaluated MAE exceeds `0.35 kg`.

\- \*\*Iteration Backlog (Next 3 Improvements):\*\*

&#x20; 1. \*\*Substrate Flush Age Feature:\*\* Track days since spawn inoculation to model biological yield decay across 1st, 2nd, and 3rd flushes.

&#x20; 2. \*\*Automated Log Rotation \& S3/Database Sink:\*\* Migrate `logs/predictions.csv` to persistent cloud storage with automated weekly actual-vs-predicted drift dashboards.

&#x20; 3. \*\*Multi-Polyhouse Horizon Forecasting:\*\* Extend single-day point predictions to 3-day rolling harvest forecasts using lagged weather forecasts.



\---



\## 6. Known Limitations \& Self-Reflection

\- \*\*Limitations:\*\*

&#x20; - \*\*Dataset Size \& Seasonality:\*\* A single annual cycle limits exposure to rare multi-year weather extremes.

&#x20; - \*\*Extrapolation Bounds:\*\* Tree-based ensembles cannot extrapolate beyond the minimum/maximum yield values observed in training data during severe HVAC failures.

\- \*\*Key Takeaways \& Growth Areas:\*\*

&#x20; - \*\*Skills Gained:\*\* Chronological data leakage prevention, systematic hyperparameter tuning with `TimeSeriesSplit`, and resilient full-stack ML deployment on Streamlit Cloud.

&#x20; - \*\*Areas to Improve:\*\* Incorporating automated CI/CD GitHub Actions for `pytest` validation and adding substrate batch metadata earlier in feature engineering.



\---



\## 7. Reproducibility Appendix

To reproduce the pipeline or run the web application locally:

```cmd

git clone \[https://github.com/goutham420-debug/nexforz\_field\_forecast.git](https://github.com/goutham420-debug/nexforz\_field\_forecast.git)

cd nexforz\_field\_forecast

python -m venv venv

venv\\Scripts\\activate

pip install -r requirements.txt

streamlit run app.py

