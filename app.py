import base64
import os

import numpy as np
import pandas as pd
import pickle
import plotly.graph_objects as go
import streamlit as st

from features import feature_row, predict_load

st.set_page_config(page_title="Electricity Consumption Forecaster", page_icon="⚡", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "xgboost_model.pkl")
SAMPLE_PATH = os.path.join(HERE, "merged_hourly_load_weather.csv")
RESULTS_DIR = os.path.join(HERE, "results")


def set_background(image_name: str):
    path = os.path.join(HERE, "assets", image_name)
    if not os.path.exists(path):
        path = os.path.join(HERE, image_name)
    if not os.path.exists(path):
        return
    ext = os.path.splitext(path)[1].lstrip(".").lower()
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    st.markdown(f"""
    <style>
    .stApp {{
        background-image:
            linear-gradient(rgba(0,0,0,0.55), rgba(0,0,0,0.55)),
            url("data:image/{mime};base64,{b64}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    [data-testid="stHeader"] {{
        background: transparent;
    }}
    [data-testid="stSidebar"] > div:first-child {{
        background-color: rgba(0, 0, 0, 0.45);
    }}
    </style>
    """, unsafe_allow_html=True)


set_background("bg.jpg")


# ----------------------------------------------------------------------------- loading
@st.cache_resource
def load_bundle():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


bundle = load_bundle()
model = bundle["model"]
FEATURES = bundle["features"]
HORIZON = bundle["horizon"]
TARGET = bundle["target"]
COUNTRY = bundle["country"]
USES_WEATHER = bundle.get("uses_weather", False)
MIN_HISTORY = HORIZON + 168  # rows needed to build every lag / rolling feature


def clean_history(df: pd.DataFrame, dt_col: str, val_col: str) -> pd.Series:
    d = df[[dt_col, val_col]].copy()
    d[dt_col] = pd.to_datetime(d[dt_col], errors="coerce")
    d = d.dropna().sort_values(dt_col).drop_duplicates(dt_col).set_index(dt_col)
    s = d[val_col].astype(float).asfreq("60min").interpolate(limit=24)
    return s.dropna()


def history_picker(key: str):
    """Let the user use the bundled sample data or upload a CSV. Returns an hourly Series or None."""
    options = (["Sample data (bundled)"] if os.path.exists(SAMPLE_PATH) else []) + ["Upload CSV"]
    source = st.radio("History source", options, horizontal=True, key=f"src_{key}")

    if source == "Upload CSV":
        up = st.file_uploader(
            f"Hourly history CSV (at least {MIN_HISTORY} rows, with a datetime column and a load column in MW)",
            type="csv", key=f"up_{key}",
        )
        if up is None:
            st.info("Upload a CSV to continue. Format example: merged_hourly_load_weather.csv.")
            return None
        df = pd.read_csv(up)
    else:
        df = pd.read_csv(SAMPLE_PATH)

    cols = list(df.columns)
    c1, c2 = st.columns(2)
    dt_default = next((i for i, c in enumerate(cols) if c.lower() == "datetime"), 0)
    val_default = (
        cols.index(TARGET) if TARGET in cols
        else (cols.index("load") if "load" in cols else min(1, len(cols) - 1))
    )
    dt_col = c1.selectbox("Datetime column", cols, index=dt_default, key=f"dt_{key}")
    val_col = c2.selectbox("Load column (MW)", cols, index=val_default, key=f"val_{key}")
    try:
        s = clean_history(df, dt_col, val_col)
    except Exception as e:
        st.error(f"Could not read the file: {e}")
        return None
    if len(s) < MIN_HISTORY:
        st.error(f"Need at least {MIN_HISTORY} consecutive hourly rows; found {len(s)}.")
        return None
    st.caption(f"History: {s.index[0]:%Y-%m-%d %H:%M} → {s.index[-1]:%Y-%m-%d %H:%M} ({len(s)} hours)")
    return s


def weather_inputs(key: str):
    """Only shown if the model was trained with weather features."""
    if not USES_WEATHER:
        return None
    c1, c2 = st.columns(2)
    t = c1.number_input("Temperature (°C)", -5.0, 55.0, 30.0, key=f"t_{key}")
    h = c2.number_input("Relative humidity (%)", 0.0, 100.0, 50.0, key=f"h_{key}")
    weather_dict = {
        "temperature_2m": t,
        "relative_humidity_2m": h,
        "cooling_deg": max(t - 25.0, 0.0),
        "dew_point_2m": t - ((100.0 - h) / 5.0),
        "windspeed_10m": 6.5,
        "winddirection_10m": 250.0,
        "cloudcover": 10.0,
        "pressure_msl": 1010.0,
        "precipitation": 0.0,
    }
    return {k: v for k, v in weather_dict.items() if k in FEATURES}


def build_future_history(history: pd.Series, target_ts: pd.Timestamp, extra=None) -> tuple[pd.Series, bool]:
    """
    Returns (active_history, is_future_simulated).
    - If target_ts is within the historical range + HORIZON, returns original history.
    - If within 14 days past the end of history, bridges via recursive hour-by-hour forecast.
    - If further in the future (e.g. 2026/2027), maps prior 168h lags from the matching 52-week
      seasonal/day-of-week window while evaluating target_ts with future calendar, holiday & weather features.
    """
    hi = history.index[-1] + pd.Timedelta(hours=HORIZON)
    if target_ts <= hi:
        return history, False

    gap_hours = int((target_ts - history.index[-1]) / pd.Timedelta(hours=1))
    if gap_hours <= 336:
        fc = recursive_forecast(history, gap_hours, extra)
        return pd.concat([history, fc]), True

    window = pd.date_range(target_ts - pd.Timedelta(hours=168), target_ts - pd.Timedelta(hours=1), freq="1h")
    vals = {}
    for t in window:
        ref = t
        while ref > history.index[-1]:
            ref = ref - pd.Timedelta(days=364)
        vals[t] = float(history.asof(ref))
    return pd.Series(vals), True


def recursive_forecast(history: pd.Series, hours: int, extra=None) -> pd.Series:
    """Predict hour by hour; every prediction becomes part of the history for the next step."""
    values = history.iloc[-(MIN_HISTORY + 24):].to_dict()
    ts = history.index[-1]
    out = {}
    for _ in range(hours):
        ts = ts + pd.Timedelta(hours=1)
        row = feature_row(values, ts, FEATURES, HORIZON, COUNTRY, extra)
        pred = predict_load(bundle, row)
        values[ts] = pred
        out[ts] = pred
    return pd.Series(out, name="forecast")


# ----------------------------------------------------------------------------- sidebar
st.sidebar.markdown("## ⚡ GridSight")
st.sidebar.caption("XGBoost hourly demand model")
page = st.sidebar.radio(
    "View",
    ["Single prediction", "Forecast from history", "Model performance", "About the model"],
)

st.title("Electricity Consumption Forecaster")

# ----------------------------------------------------------------------------- page 1
if page == "Single prediction":
    st.write(f"Predict demand for any historical or future hour (model horizon: {HORIZON} h ahead).")
    hist = history_picker("single")
    if hist is not None:
        lo = hist.index[0] + pd.Timedelta(hours=MIN_HISTORY - 1)
        max_future = pd.Timestamp("2027-12-31").date()
        default_date = min(max(pd.Timestamp.today().date(), lo.date()), max_future)

        c1, c2 = st.columns(2)
        d = c1.date_input("Date", value=default_date, min_value=lo.date(), max_value=max_future)
        hour = c2.selectbox("Hour", list(range(24)), index=14, format_func=lambda h: f"{h:02d}:00")
        if d is None:
            st.info("Select or finish typing a valid date.")
            st.stop()
        ts = pd.Timestamp(d) + pd.Timedelta(hours=hour)
        extra = weather_inputs("single")

        if ts < lo:
            st.warning(f"Pick a time on or after {lo:%Y-%m-%d %H:%M} "
                       f"(at least {MIN_HISTORY} hours of prior history are required).")
        else:
            active_hist, simulated = build_future_history(hist, ts, extra)
            row = feature_row(active_hist, ts, FEATURES, HORIZON, COUNTRY, extra)
            pred = predict_load(bundle, row)
            prev = active_hist.get(ts - pd.Timedelta(hours=24), np.nan)
            actual = hist.get(ts, np.nan)

            if simulated:
                st.caption(
                    f"Future prediction mode: CSV history ends at {hist.index[-1]:%Y-%m-%d %H:%M}. "
                    f"Prior lag context is bridged from seasonal/recursive history while evaluating "
                    f"{ts:%Y-%m-%d %H:%M} calendar, Delhi holiday, and weather inputs."
                )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted demand", f"{pred:,.0f} MW",
                      None if np.isnan(prev) else f"{pred - prev:+,.0f} MW vs yesterday")
            m2.metric("Day of week", ts.day_name())
            m3.metric("Hour", f"{ts.hour:02d}:00")
            if not np.isnan(actual):
                m4.metric("Actual (in history)", f"{actual:,.0f} MW",
                          f"error {pred - actual:+,.0f} MW ({abs(pred - actual) / actual * 100:.1f}%)",
                          delta_color="off")

            shown = active_hist.loc[ts - pd.Timedelta(hours=72): ts + pd.Timedelta(hours=1)]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=shown.index, y=shown.values,
                                     name="Seasonal baseline" if simulated else "History", mode="lines"))
            fig.add_trace(go.Scatter(x=[ts], y=[pred], name="Prediction", mode="markers",
                                     marker=dict(size=12, color="#e0334c")))
            fig.update_layout(height=380, yaxis_title="MW", margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig)

# ----------------------------------------------------------------------------- page 2
elif page == "Forecast from history":
    st.write("Forecast upcoming hours recursively. Each predicted hour feeds into the next step.")
    hist = history_picker("forecast")
    if hist is not None:
        mode = st.radio(
            "Forecast start point",
            ["Future date (2026+)", "Immediately after CSV end (2025-03-25)"],
            horizontal=True,
        )
        if mode == "Future date (2026+)":
            start_d = st.date_input(
                "Forecast start date",
                value=pd.Timestamp.today().date(),
                min_value=hist.index[-1].date(),
                max_value=pd.Timestamp("2027-12-31").date(),
            )
            if start_d is None:
                st.info("Select or finish typing a valid start date.")
                st.stop()
            start_ts = pd.Timestamp(start_d)
        else:
            start_ts = hist.index[-1] + pd.Timedelta(hours=1)

        hours = st.slider("Hours to forecast", 1, 168, 24)
        extra = weather_inputs("forecast")
        if USES_WEATHER:
            st.caption("The same temperature and humidity are assumed for all forecast hours.")

        base_hist, simulated = build_future_history(hist, start_ts, extra)
        fc = recursive_forecast(base_hist, hours, extra)

        k1, k2, k3 = st.columns(3)
        k1.metric("Peak forecast", f"{fc.max():,.0f} MW")
        k2.metric("Peak time", f"{fc.idxmax():%a %d %b %H:%M}")
        k3.metric("Average forecast", f"{fc.mean():,.0f} MW")

        past = base_hist.iloc[-168:]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=past.index, y=past.values,
                                 name="Seasonal baseline" if simulated else "History", mode="lines"))
        fig.add_trace(go.Scatter(x=fc.index, y=fc.values, name="Forecast", mode="lines",
                                 line=dict(color="#e0334c")))
        fig.update_layout(height=420, yaxis_title="MW", margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig)

        st.download_button("Download forecast CSV",
                           fc.rename_axis("Datetime").reset_index().to_csv(index=False),
                           "forecast.csv", "text/csv")

# ----------------------------------------------------------------------------- page 3
elif page == "Model performance":
    st.subheader("Test-set performance")
    m = bundle.get("metrics", {})
    if m:
        c = st.columns(4)
        c[0].metric("MAE", f"{m['MAE']:,.1f} MW")
        c[1].metric("RMSE", f"{m['RMSE']:,.1f} MW")
        c[2].metric("MAPE", f"{m['MAPE_%']:.2f} %")
        c[3].metric("R²", f"{m['R2']:.3f}")

    table = os.path.join(RESULTS_DIR, "results_table.csv")
    if os.path.exists(table):
        st.subheader("Model comparison (time-based test set)")
        st.dataframe(pd.read_csv(table, index_col=0))
    cv = os.path.join(RESULTS_DIR, "walk_forward_cv.csv")
    if os.path.exists(cv):
        st.subheader("Walk-forward cross-validation (XGBoost)")
        st.dataframe(pd.read_csv(cv, index_col=0))
    peak_tbl = os.path.join(RESULTS_DIR, "peak_vs_offpeak.csv")
    if os.path.exists(peak_tbl):
        st.subheader("Peak vs. off-peak error analysis")
        st.dataframe(pd.read_csv(peak_tbl, index_col=0))

    plots = [("actual_vs_predicted.png", "Actual vs predicted"),
             ("error_analysis.png", "Error by hour and day of week"),
             ("feature_importance.png", "Feature importance"),
             ("shap_summary.png", "SHAP summary"),
             ("fft_spectrum.png", "FFT spectrum of demand"),
             ("stl_decomposition.png", "STL decomposition")]
    found = [(f, t) for f, t in plots if os.path.exists(os.path.join(RESULTS_DIR, f))]
    if not found and not os.path.exists(table):
        st.info("Run train.py to generate the results/ folder next to app.py.")
    for fname, title in found:
        st.subheader(title)
        st.image(os.path.join(RESULTS_DIR, fname))

# ----------------------------------------------------------------------------- page 4
else:
    st.subheader("How it works")
    st.write(f"The model is an XGBoost regressor trained on hourly electricity demand. "
             f"It predicts demand **{HORIZON} hour(s) ahead** from the following {len(FEATURES)} inputs:")
    meaning = {
        "lag_1h": "Demand 1 hour earlier (MW)", "lag_2h": "Demand 2 hours earlier (MW)",
        "lag_24h": "Demand 24 hours earlier (MW)", "lag_48h": "Demand 48 hours earlier (MW)",
        "lag_168h": "Demand same hour last week (MW)",
        "roll_mean_24h": "Mean demand over the previous 24 hours",
        "roll_mean_7d": "Mean demand over the previous 7 days",
        "hour_sin": "Hour of day (cyclical sine)", "hour_cos": "Hour of day (cyclical cosine)",
        "month_sin": "Month (cyclical sine)", "month_cos": "Month (cyclical cosine)",
        "day_of_week": "Monday = 0 ... Sunday = 6", "is_weekend": "1 on Saturday/Sunday",
        "is_holiday": "1 on Indian public holidays / festivals (Delhi)",
        "temperature_2m": "Air temperature at 2 m (°C)",
        "relative_humidity_2m": "Relative humidity at 2 m (%)",
        "dew_point_2m": "Dew point temperature at 2 m (°C)",
        "windspeed_10m": "Wind speed at 10 m (km/h)",
        "winddirection_10m": "Wind direction at 10 m (°)",
        "cloudcover": "Total cloud cover (%)",
        "pressure_msl": "Sea-level atmospheric pressure (hPa)",
        "precipitation": "Hourly precipitation (mm)",
        "cooling_deg": "Degrees above 25 °C (proxy for air-conditioning load)",
    }
    st.table(pd.DataFrame({"Feature": FEATURES, "Meaning": [meaning.get(f, "") for f in FEATURES]}))
    st.write("`Year` is deliberately **not** a feature, so the model can be used on dates beyond the training "
             "period without extrapolating a trend it has never seen.")
    n = getattr(model, "best_iteration", None)
    st.caption(f"Trees used: {n + 1 if n is not None else 'n/a'}. Split is chronological (no shuffling).")
