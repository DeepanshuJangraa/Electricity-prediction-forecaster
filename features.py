"""
Shared feature engineering for train.py AND the Streamlit app (app.py).
Keeping it in one file guarantees the app builds exactly the features the model was trained on.
"""
import numpy as np
import pandas as pd

LAGS = (1, 2, 24, 48, 168)  # hours
WEATHER_COLS = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "windspeed_10m",
    "winddirection_10m",
    "cloudcover",
    "pressure_msl",
    "dew_point_2m",
)


def _add_calendar(out: pd.DataFrame, country: str | None = None) -> pd.DataFrame:
    """Cyclical time encodings, weekend flag and (optionally) public-holiday flag."""
    idx = out.index
    hour = idx.hour.to_numpy()
    month = idx.month.to_numpy()
    dow = idx.dayofweek.to_numpy()

    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    out["day_of_week"] = dow
    out["is_weekend"] = (dow >= 5).astype(int)

    if country:  # e.g. "IN" for India (Diwali, Holi, Eid, ...), "US" for AEP data
        import holidays

        valid_years = idx.year.dropna()
        years = range(int(valid_years.min()), int(valid_years.max()) + 1)
        subdiv = "DL" if country == "IN" else None
        hol = holidays.country_holidays(country, subdiv=subdiv, years=years)
        out["is_holiday"] = pd.Index(idx.date).isin(list(hol.keys())).astype(int)

    return out


def build_features(df, target="load", horizon=1, country="IN", weather=None):
    """
    df       : hourly DataFrame indexed by datetime, containing `target` (and optional weather cols)
    horizon  : 1 -> uses lags 1, 2, 24, 48, 168 (recursive rollout for multi-hour forecasts)
    weather  : optional separate weather DataFrame; if None, uses weather columns already in `df`
    """
    out = df[[target]].copy()
    y = out[target]

    for lag in LAGS:
        if lag >= horizon:
            out[f"lag_{lag}h"] = y.shift(lag)

    base = y.shift(horizon)  # only information available at forecast time
    out["roll_mean_24h"] = base.rolling(24).mean()
    out["roll_mean_7d"] = base.rolling(168).mean()

    out = _add_calendar(out, country)

    if weather is not None:
        out = out.join(weather, how="left")
    else:
        present_weather = [c for c in WEATHER_COLS if c in df.columns]
        if present_weather:
            out = out.join(df[present_weather], how="left")

    if "temperature_2m" in out.columns:
        out["cooling_deg"] = np.maximum(out["temperature_2m"] - 25.0, 0.0)

    return out.dropna()


def feature_row(history: pd.Series, ts, features, horizon=1, country="IN", extra=None):
    """
    Build ONE feature row for timestamp `ts` from a history Series (hourly, DatetimeIndex).
    `extra` = dict of weather values, e.g. {"temperature_2m": 35.0, "relative_humidity_2m": 40.0}
    """
    ts = pd.Timestamp(ts)

    def g(lag):
        return history.get(ts - pd.Timedelta(hours=lag), np.nan)

    row = {f"lag_{lag}h": g(lag) for lag in LAGS if lag >= horizon}
    row["roll_mean_24h"] = np.nanmean([g(horizon + k) for k in range(24)])
    row["roll_mean_7d"] = np.nanmean([g(horizon + k) for k in range(168)])

    out = pd.DataFrame(row, index=pd.DatetimeIndex([ts]))
    out = _add_calendar(out, country)
    for k, v in (extra or {}).items():
        out[k] = v
    if "temperature_2m" in out.columns and "cooling_deg" not in out.columns:
        out["cooling_deg"] = max(float(out["temperature_2m"].iloc[0]) - 25.0, 0.0)
    for col in features:
        if col not in out.columns:
            out[col] = 0.0
    return out[features]


def predict_load(bundle, row: pd.DataFrame) -> float:
    """Prediction in MW from a one-row feature frame. Handles the 'ratio' target mode
    (model predicts load / previous-7-day mean, so the result is multiplied back)."""
    p = float(bundle["model"].predict(row)[0])
    if bundle.get("target_mode") == "ratio":
        p *= float(row["roll_mean_7d"].iloc[0])
    return p