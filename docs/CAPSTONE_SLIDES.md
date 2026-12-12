\# Capstone Presentation: Polyhouse Mushroom Yield Forecasting

\*\*Presenter:\*\* Goutham T | \*\*Path:\*\* AI Data Analyst (Nexforz)



\---



\## Slide 1: Title \& Project Overview

\- \*\*Project:\*\* Nexforz Polyhouse Yield Forecaster

\- \*\*Objective:\*\* Predict daily oyster mushroom harvest (`yield\_kg`) from microclimate sensor telemetry.

\- \*\*Live App:\*\* https://nexforzfieldforecast-jetusxzs9ifzbhabpztrdp.streamlit.app/

\- \*\*GitHub Repo:\*\* https://github.com/goutham420-debug/nexforz\_field\_forecast



\---



\## Slide 2: Agritech Problem \& Business Impact

\- \*\*The Challenge:\*\* Mushroom fruiting is highly sensitive to temperature, humidity, and $\\text{CO}\_2$.

\- \*\*Cost of Forecast Errors:\*\*

&#x20; - \*Under-forecasting\* $\\rightarrow$ Labor shortage, over-ripe caps, wasted yield.

&#x20; - \*Over-forecasting\* $\\rightarrow$ Missed buyer delivery contracts.

\- \*\*Goal:\*\* Provide farm managers an interactive daily forecast and "what-if" humidity simulator.



\---



\## Slide 3: Data Pipeline \& Hygiene

\- \*\*Telemetry Inputs:\*\* Temperature (°C), Relative Humidity (%), $\\text{CO}\_2$ (ppm).

\- \*\*Target:\*\* Daily harvested yield (`yield\_kg`).

\- \*\*Cleaning Steps (`src/data\_cleaning.py`):\*\*

&#x20; - Chronological ordering and date gap verification.

&#x20; - Sensor anomaly auditing and missing-value imputation.



\---



\## Slide 4: EDA \& Feature Engineering

\- \*\*Key Insight:\*\* Humidity drives fruiting body mass, while high $\\text{CO}\_2$ (>1150 ppm) restricts cap growth.

\- \*\*Engineered Feature:\*\*

&#x20; - `temp\_humid\_interaction = (temperature\_c \* humidity\_pct) / 100`

\- \*\*Leakage Prevention:\*\*

&#x20; - Strict \*\*80/20 chronological split\*\* (no random shuffling).

&#x20; - `MinMaxScaler` fit exclusively on training data.



\---



\## Slide 5: Modeling \& Validation Strategy

\- \*\*Validation:\*\* 5-fold `TimeSeriesSplit` cross-validation on training set + untouched 20% hold-out test set.

\- \*\*Models Evaluated:\*\*

&#x20; 1. Baseline Linear Regression

&#x20; 2. Default Random Forest Regressor

&#x20; 3. Tuned Random Forest (`GridSearchCV` over depth, estimators, leaf size)



\---



\## Slide 6: Model Comparison \& Champion Selection

\- \*\*Why MAE (kg)?\*\* Directly measures daily harvest planning error in kilograms.

\- \*\*Results Summary:\*\*

&#x20; - Linear Baseline: Highest error; fails to capture non-linear microclimate thresholds.

&#x20; - Tuned Random Forest (\*\*Champion\*\*): Lowest CV MAE (\~0.18 kg) and Test MAE (\~0.17 kg) with strong $R^2$ (\~0.88).

\- \*\*Artifact:\*\* Saved to `models/champion.joblib`.



\---



\## Slide 7: Live Streamlit Application Demo

\- \*\*Architecture (`app.py`):\*\*

&#x20; - `@st.cache\_resource` for fast model loading + cross-version fallback safeguard.

&#x20; - Real-time sidebar sliders for Temperature, Humidity, and $\\text{CO}\_2$.

&#x20; - Out-of-bounds agritech alerts (`st.warning`) and dynamic humidity sensitivity curve.

\- \*(Show live browser demo or backup screenshot)\*



\---



\## Slide 8: Production Monitoring \& Iteration Plan

\- \*\*Inference Logging:\*\* Every prediction logs timestamp, sensor inputs, and output to `logs/predictions.csv`.

\- \*\*Retrain Triggers (`docs/monitoring.md`):\*\*

&#x20; - >15% of 14-day sensor inputs outside calibrated bounds.

&#x20; - Weekly rolling MAE exceeds `0.35 kg`.

\- \*\*Next Iterations:\*\* Add substrate flush age, cloud database logging, and 3-day horizon forecasts.



\---



\## Slide 9: Limitations \& Lessons Learned

\- \*\*Known Limitations:\*\* Single-year seasonality window; tree models cannot extrapolate beyond historical extreme yields.

\- \*\*Lessons Learned:\*\*

&#x20; - Catching data leakage early with temporal splits prevents inflated offline scores.

&#x20; - Cross-environment dependency management (`requirements.txt` \& fallback training) is critical for cloud deployment.



\---



\## Slide 10: Q\&A \& Thank You

\- \*\*Repository:\*\* https://github.com/goutham420-debug/nexforz\_field\_forecast

\- \*\*Live Simulator:\*\* https://nexforzfieldforecast-jetusxzs9ifzbhabpztrdp.streamlit.app/

\- Ready for questions!

