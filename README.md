# ⚡ GridSight – Delhi Electricity Demand Forecaster

Hourly electricity demand forecasting for **Delhi, India** using machine learning (XGBoost) with weather and calendar features, plus a Streamlit web app.
B.Tech Minor Project (7th semester), Department of Electronics & Communication Engineering, Delhi Technological University.

**Live demo:** <PASTE YOUR STREAMLIT APP LINK HERE>

---

## 1. Problem statement
Accurate short-term load forecasting helps grid operators schedule generation, manage peaks and reduce costs.
Delhi's demand is strongly weather-driven (summer cooling load), which makes forecasting non-trivial.
This project predicts Delhi's hourly demand **24 hours ahead** and compares the proposed XGBoost model against baseline methods.

## 2. Dataset
- *Multi-Year Hourly Electricity Demand and Weather Dataset for Probabilistic Load Forecasting and Energy Management in Delhi India*,
  S. Singh, IEEE DataPort, 2026, doi:10.21227/wrt1-g704 (CC BY 4.0).
- 60,593 hourly records, 1 Jan 2018 – 25 Mar 2025, with load, temperature, humidity, precipitation, wind, cloud cover, pressure and dew point.
- Only **temperature and relative humidity** are used as weather inputs.
- **Preprocessing:** the series was placed on a regular hourly grid (2,786 of 63,379 hours, 4.4 %, are missing; gaps up to 6 h are
  linearly interpolated, longer gaps are left out).
- **Units:** the raw `load` column ranges from about 14,000 to 103,000. Divided by 12 it gives a mean of about 3,770 MW and a maximum of about 8,565 MW,
  which matches the scale of Delhi's reported peak demand. The raw values therefore appear to be the sum of twelve 5-minute readings per hour,
  and the load is divided by 12 to obtain hourly average MW. *This is inferred from the magnitudes and has not been confirmed with the dataset author.*
  (MAPE and R² do not depend on this scaling.)

## 3. Methodology

### Features (15)
| Feature | Description |
|---|---|
| `lag_24h`, `lag_48h`, `lag_168h` | Demand 1 day, 2 days and 1 week earlier |
| `roll_mean_24h`, `roll_mean_7d` | Rolling mean of demand over the previous 24 hours / 7 days (ending 24 h before the target hour) |
| `hour_sin`, `hour_cos`, `month_sin`, `month_cos` | Cyclical encoding of hour and month |
| `day_of_week`, `is_weekend`, `is_holiday` | Calendar information (Indian public holidays and festivals) |
| `temp_c`, `humidity`, `cooling_deg` | Temperature, relative humidity, and degrees above 25 °C (proxy for air-conditioning load) |

- `Year` is **not** a feature, so the model does not rely on a trend it has never seen.
- **No data leakage:** for a 24-hour-ahead forecast only information available 24 hours earlier is used, so lags shorter than 24 h are excluded.
- Weather values are the observed values at the target hour. In real operation, weather *forecasts* would be used instead.

### Relative target
Delhi's demand grows over time (mean demand: about 3,300–3,990 MW in 2018–2023, but 4,372 MW in 2024), and tree models cannot predict levels outside the range they were trained on.
The proposed model therefore predicts **demand divided by the previous 7-day mean** and multiplies the result back. The absolute-target XGBoost is reported as well for comparison.

### Models compared
Persistence (same hour yesterday / last week), Ridge regression, Random Forest, XGBoost (absolute target), **XGBoost (relative target, proposed)**,
and an equal-weight average of Ridge and the proposed XGBoost (no tuning).

### Evaluation
- Chronological split: train 2018–2023 (the last 10 % of it used for early stopping), **test 1 Jan 2024 – 25 Mar 2025** (10,704 hours). No shuffling.
- Metrics: MAE, RMSE, MAPE, R². Also 5-fold walk-forward validation and error analysis by hour, weekday and peak/off-peak (18:00–22:00).

## 4. Results (test set, 24-hour-ahead)

| Model | MAE (MW) | RMSE (MW) | MAPE (%) | R² |
|---|---|---|---|---|
| Persistence (same hour last week) | 416.7 | 643.7 | 10.26 | 0.787 |
| Persistence (same hour yesterday) | 227.6 | 350.5 | 5.50 | 0.937 |
| Random Forest | 242.9 | 381.1 | 5.29 | 0.926 |
| XGBoost (absolute target) | 232.4 | 348.2 | 5.13 | 0.938 |
| Ridge regression | 206.9 | 315.2 | 5.09 | 0.949 |
| **XGBoost (relative target) – proposed** | 209.8 | **301.1** | **4.79** | **0.953** |
| Ridge + XGBoost (simple average) | **188.7** | 279.8 | 4.44 | 0.960 |

Walk-forward cross-validation (proposed XGBoost, 5 folds): MAE = 184.0 ± 80.3 MW, RMSE = 257.8 ± 89.9 MW, MAPE = 4.51 ± 0.76 %, R² = 0.924 ± 0.037.

**Observations**
- Predicting demand relative to the weekly mean clearly improves XGBoost over the absolute target (RMSE 348 → 301 MW, MAPE 5.13 → 4.79 %), because it handles the demand growth between the training and test years.
- Ridge regression is a strong baseline here: its MAE is about the same as the proposed XGBoost (206.9 vs 209.8 MW), while XGBoost is better on RMSE, MAPE and R². The two models make different errors, and a simple average of them gives the lowest error overall.
- The forecast error is similar at peak and off-peak hours (MAPE 4.60 % vs 4.84 %). The model tends to slightly under-predict the sharpest summer peaks.
- Feature importance and SHAP show that yesterday's demand, the hour of day, the month and the cooling-degree (temperature) features matter most.

![Actual vs predicted](results/actual_vs_predicted.png)
![Error analysis](results/error_analysis.png)
![Feature importance](results/feature_importance.png)
![SHAP summary](results/shap_summary.png)

### Signal-processing analysis
The FFT of the demand signal is dominated by a **24-hour** (daily) component with a **12-hour** harmonic; a weaker weekly (~168 h) component is also visible.
STL decomposition separates the trend, daily seasonality and residual.

![FFT spectrum](results/fft_spectrum.png)
![STL decomposition](results/stl_decomposition.png)

## 5. Web app
- **Single prediction** – predicted demand for a chosen date and hour from the recent history (and weather inputs).
- **Forecast from history** – recursive forecast of up to 168 hours with a CSV download.
- **Model performance** – metrics, model comparison and plots.
- **About the model** – feature descriptions.

## 6. Project structure
```
├── app.py                  # Streamlit web app
├── features.py             # Feature engineering shared by training and the app
├── train.py                # Training, baselines, evaluation and analysis
├── make_sample.py          # Creates the sample history used by the app
├── xgboost_model.pkl       # Trained model bundle
├── sample_history.csv      # Demo data for the app (last 30 days, in MW)
├── results/                # Tables and plots generated by train.py
├── requirements.txt        # Packages needed to run the app
└── requirements-train.txt  # Extra packages for training / analysis
```

## 7. How to run
```bash
pip install -r requirements-train.txt

# train (place the dataset CSV in the project folder as delhi.csv)
python train.py --csv delhi.csv --datetime-col datetime --target load \
    --temp-col temperature_2m --humidity-col relative_humidity_2m \
    --test-start 2024-01-01 --country IN --divide-by 12

copy results\xgboost_model.pkl xgboost_model.pkl
python make_sample.py delhi.csv --datetime-col datetime --load-col load --divide-by 12
streamlit run app.py
```

## 8. Limitations
- Data ends in March 2025, so the test period contains only one summer (2024) and no later data.
- The load unit was inferred (see Section 2) and not confirmed with the author.
- Weather inputs are observed values; operational use would need weather forecasts, which add error.
- The demand level in 2024 is higher than in training years; the relative target reduces but does not remove this effect.
- The 2020 COVID period is included in training without special treatment.
- In the recursive multi-day forecast, errors accumulate as predictions feed later steps.

## 9. Future work
- Probabilistic forecasts (prediction intervals), additional weather variables (wind, cloud cover, dew point), and LSTM / Temporal Fusion Transformer models.
- Retraining on newer Delhi SLDC data and tuning the Ridge/XGBoost ensemble weights.
- Integration with smart-meter (IoT) data for real-time forecasting.

## 10. References
1. S. Singh, "Multi-Year Hourly Electricity Demand and Weather Dataset for Probabilistic Load Forecasting and Energy Management in Delhi India," IEEE DataPort, 2026, doi:10.21227/wrt1-g704.
2. T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," KDD, 2016.
3. <ADD 3–4 load-forecasting papers you have actually read>

## Author
Deepanshu Jangra – B.Tech ECE, Delhi Technological University
Guide: <NAME OF YOUR PROJECT GUIDE>