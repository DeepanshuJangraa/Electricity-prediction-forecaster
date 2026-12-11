#!/usr/bin/env python3
"""
GridSight - training, baseline comparison, evaluation and analysis pipeline.

Examples
--------
# AEP (original dataset), 24-hour-ahead model
python train.py --csv AEP_hourly.csv --datetime-col Datetime --target AEP_MW --country US

# AEP, 1-hour-ahead model (uses lag_1h and lag_2h)
python train.py --csv AEP_hourly.csv --target AEP_MW --horizon 1 --country US --out results_h1

# Delhi data whose CSV already contains weather columns
python train.py --csv delhi.csv --datetime-col <date col> --target <load col> \
    --temp-col <temperature col> --humidity-col <humidity col> --test-start 2024-01-01 --country IN --out results_delhi

# Delhi load only -> download weather automatically from Open-Meteo
python train.py --csv delhi.csv --datetime-col <date col> --target <load col> \
    --test-start 2024-01-01 --country IN --lat 28.61 --lon 77.21 --tz Asia/Kolkata --out results_delhi

Add --sarima for the (slow) SARIMA baseline.
"""
import argparse
import pickle
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from features import build_features

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------------- helpers
def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    nz = y != 0
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "MAPE_%": float(np.mean(np.abs((y[nz] - p[nz]) / y[nz])) * 100),
        "R2": r2_score(y, p),
    }


def load_data(path, dt_col, target, temp_col=None, hum_col=None):
    """Returns (hourly load DataFrame, weather DataFrame or None).
    Automatically detects merged Open-Meteo weather columns if present in the CSV."""
    raw = pd.read_csv(path)
    raw[dt_col] = pd.to_datetime(raw[dt_col], errors="coerce")
    raw = raw.dropna(subset=[dt_col]).sort_values(dt_col).set_index(dt_col)

    open_meteo_cols = [
        "temperature_2m", "relative_humidity_2m", "precipitation",
        "windspeed_10m", "winddirection_10m", "cloudcover",
        "pressure_msl", "dew_point_2m",
    ]
    cols = {target: target}
    if temp_col and temp_col in raw.columns:
        cols[temp_col] = "temperature_2m"
    if hum_col and hum_col in raw.columns:
        cols[hum_col] = "relative_humidity_2m"
    for c in open_meteo_cols:
        if c in raw.columns and c not in cols:
            cols[c] = c

    df = raw[list(cols)].rename(columns=cols).apply(pd.to_numeric, errors="coerce")
    df.index.name = "Datetime"
    df = df.resample("60min").mean()  # regular hourly grid; empty hours become NaN

    missing = int(df[target].isna().sum())
    print(f"Loaded {len(df)} hourly rows, {missing} missing -> interpolating gaps up to 24h")
    df = df.interpolate(limit=24)
    df = df.dropna(subset=[target])

    weather_cols = [c for c in open_meteo_cols if c in df.columns]
    weather = None
    if weather_cols:
        weather = df[weather_cols].copy()
        if "temperature_2m" in weather:
            weather["cooling_deg"] = (weather["temperature_2m"] - 25).clip(lower=0)
    return df[[target]], weather

def fetch_weather(lat, lon, start, end, tz, cache):
    """Hourly temperature + humidity from the free Open-Meteo archive API."""
    cache = Path(cache)
    if cache.exists():
        print(f"Using cached weather: {cache}")
        return pd.read_csv(cache, parse_dates=["Datetime"]).set_index("Datetime")
    import requests

    frames = []
    for year in range(start.year, end.year + 1):
        s = max(pd.Timestamp(year, 1, 1), start).date()
        e = min(pd.Timestamp(year, 12, 31), end).date()
        r = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params=dict(latitude=lat, longitude=lon, start_date=str(s), end_date=str(e),
                        hourly="temperature_2m,relative_humidity_2m", timezone=tz),
            timeout=90,
        )
        r.raise_for_status()
        h = r.json()["hourly"]
        frames.append(pd.DataFrame({
            "Datetime": pd.to_datetime(h["time"]),
            "temp_c": h["temperature_2m"],
            "humidity": h["relative_humidity_2m"],
        }))
        print(f"  weather {year} ok")
    w = pd.concat(frames).drop_duplicates("Datetime").set_index("Datetime")
    w["cooling_deg"] = (w["temp_c"] - 25).clip(lower=0)  # proxy for AC load
    w.reset_index().to_csv(cache, index=False)
    return w


# ----------------------------------------------------------------------------- analysis
def error_analysis(y_true, y_pred, out, peak_hours=(14, 15, 16, 17, 21, 22, 23)):
    d = pd.DataFrame({"y": y_true, "p": y_pred})
    d["abs_err"] = (d.y - d.p).abs()
    d["pct_err"] = d.abs_err / d.y * 100

    by_hour = d.groupby(d.index.hour)[["abs_err", "pct_err"]].mean().round(2)
    by_dow = d.groupby(d.index.dayofweek)[["abs_err", "pct_err"]].mean().round(2)
    d["period"] = np.where(d.index.hour.isin(list(peak_hours)), "Peak Hours", "Off-Peak Hours")
    by_period = d.groupby("period")[["abs_err", "pct_err"]].mean().round(2)

    by_hour.to_csv(out / "error_by_hour.csv")
    by_dow.to_csv(out / "error_by_dayofweek.csv")
    by_period.to_csv(out / "peak_vs_offpeak.csv")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    by_hour["abs_err"].plot.bar(ax=ax[0], title="MAE by hour of day"); ax[0].set_xlabel("Hour")
    by_dow["abs_err"].plot.bar(ax=ax[1], title="MAE by day of week (0=Mon)"); ax[1].set_xlabel("Day")
    for a in ax:
        a.set_ylabel("MAE (MW)")
    plt.tight_layout(); plt.savefig(out / "error_analysis.png", dpi=150); plt.close()


def spectral_analysis(y, out):
    """FFT (periodicity) + STL decomposition -> the signal-processing / ECE section of the report."""
    x = y.dropna().to_numpy(float)
    x = x - x.mean()
    n = len(x)
    amp = np.abs(np.fft.rfft(x * np.hanning(n))) * 2 / n
    freq = np.fft.rfftfreq(n, d=1.0)  # cycles per hour
    period = 1 / freq[1:]
    amp = amp[1:]

    sel = (period >= 2) & (period <= 24 * 30)
    a = amp[sel]
    # simple local-maximum peak finder (numpy only, so scipy.signal is not needed)
    is_peak = np.r_[False, (a[1:-1] > a[:-2]) & (a[1:-1] > a[2:]), False] & (a > a.max() * 0.02)
    peaks = np.flatnonzero(is_peak)
    peaks = peaks[period[sel][peaks] <= 240]  # label only periods up to 10 days
    top = []
    for i in peaks[np.argsort(a[peaks])[::-1]]:  # strongest first, skip peaks within 5 % of a kept period
        if all(abs(period[sel][i] / period[sel][j] - 1) > 0.05 for j in top):
            top.append(i)
        if len(top) == 5:
            break
    print("\nDominant periods (hours):", [round(float(period[sel][i]), 1) for i in top])

    plt.figure(figsize=(10, 4))
    plt.semilogx(period[sel], amp[sel])
    for i in top:
        plt.annotate(f"{period[sel][i]:.0f} h", (period[sel][i], amp[sel][i]),
                     textcoords="offset points", xytext=(5, 5))
    plt.xlabel("Period (hours)"); plt.ylabel("Amplitude (MW)"); plt.title("FFT spectrum of electricity demand")
    plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig(out / "fft_spectrum.png", dpi=150); plt.close()

    try:
        from statsmodels.tsa.seasonal import STL

        seg = y.dropna().iloc[-24 * 60:]
        res = STL(seg, period=24, robust=True).fit()
        fig = res.plot(); fig.set_size_inches(11, 7)
        plt.tight_layout(); plt.savefig(out / "stl_decomposition.png", dpi=150); plt.close()
    except Exception as e:
        print("STL skipped:", e)


def sarima_baseline(train_y, test_y, hours=168):
    """Optional: weekly SARIMA forecast (long-horizon, so not directly comparable to 24h-ahead models)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    hist = train_y.iloc[-24 * 45:]
    fit = SARIMAX(hist, order=(1, 0, 1), seasonal_order=(1, 1, 1, 24),
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=50)
    return np.asarray(fit.forecast(hours)), test_y.iloc[:hours]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="merged_hourly_load_weather.csv")
    ap.add_argument("--datetime-col", default="datetime")
    ap.add_argument("--target", default="load")
    ap.add_argument("--horizon", type=int, default=1, help="hours ahead to predict (1 or 24)")
    ap.add_argument("--test-start", default="2024-01-01")
    ap.add_argument("--country", default="IN", help="IN or US -> adds holiday flag")
    ap.add_argument("--divide-by", type=float, default=1.0,
                    help="divide the load column by this (e.g. 12 if it is a sum of twelve 5-min MW readings)")
    ap.add_argument("--target-mode", choices=["ratio", "level"], default="ratio",
                    help="ratio: XGBoost predicts load / previous-7-day mean (robust to demand growth); "
                         "level: predicts MW directly")
    ap.add_argument("--temp-col", default=None, help="temperature column in the CSV (deg C)")
    ap.add_argument("--humidity-col", default=None, help="humidity column in the CSV (%%)")
    ap.add_argument("--lat", type=float); ap.add_argument("--lon", type=float)
    ap.add_argument("--tz", default="Asia/Kolkata")
    ap.add_argument("--sarima", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(exist_ok=True, parents=True)

    # 1. data (+ optional weather) ----------------------------------------------------
    data, weather = load_data(args.csv, args.datetime_col, args.target, args.temp_col, args.humidity_col)
    if args.divide_by != 1.0:
        data[args.target] = data[args.target] / args.divide_by
        print(f"Load divided by {args.divide_by:g}")
    if weather is None and args.lat is not None and args.lon is not None:
        weather = fetch_weather(args.lat, args.lon, data.index.min(), data.index.max(),
                                args.tz, out / "weather_cache.csv")

    # 2. features ---------------------------------------------------------------------
    feat = build_features(data, args.target, args.horizon, args.country, weather)
    features = [c for c in feat.columns if c != args.target]
    print(f"\n{len(features)} features: {features}")

    test_mask = feat.index >= pd.Timestamp(args.test_start)
    train_full, test = feat[~test_mask], feat[test_mask]
    n_val = int(len(train_full) * 0.1)
    train, val = train_full.iloc[:-n_val], train_full.iloc[-n_val:]
    print(f"train {len(train)} | val {len(val)} | test {len(test)}  (time-based split, no shuffling)")

    X_tr, y_tr = train[features], train[args.target]
    X_va, y_va = val[features], val[args.target]
    X_te, y_te = test[features], test[args.target]

    # 3. baselines + models -------------------------------------------------------------
    results, preds = {}, {}

    if args.horizon <= 24:
        preds["Persistence (same hour yesterday)"] = test["lag_24h"].to_numpy()
    preds["Persistence (same hour last week)"] = test["lag_168h"].to_numpy()

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X_tr, y_tr)
    preds["Ridge regression"] = ridge.predict(X_te)

    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=42)
    rf.fit(X_tr, y_tr)
    preds["Random Forest"] = rf.predict(X_te)

    def fit_xgb(mode):
        sc_tr = X_tr["roll_mean_7d"] if mode == "ratio" else 1.0
        sc_va = X_va["roll_mean_7d"] if mode == "ratio" else 1.0
        m = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=6, subsample=0.8,
                         colsample_bytree=0.8, early_stopping_rounds=50, n_jobs=-1, random_state=42)
        m.fit(X_tr, y_tr / sc_tr, eval_set=[(X_va, y_va / sc_va)], verbose=False)
        return m

    def predict_xgb(m, X, mode):
        p = m.predict(X)
        return p * X["roll_mean_7d"].to_numpy() if mode == "ratio" else p

    names = {"level": "XGBoost (absolute target)", "ratio": "XGBoost (relative target)"}
    xgb_models = {k: fit_xgb(k) for k in ("level", "ratio")}
    for k, mdl in xgb_models.items():
        preds[names[k]] = predict_xgb(mdl, X_te, k)
        print(f"{names[k]}: best iteration {mdl.best_iteration}")
    PROPOSED = names[args.target_mode]
    preds["Ridge + XGBoost (simple average)"] = 0.5 * (preds["Ridge regression"] + preds[PROPOSED])
    PROP_LABEL = PROPOSED + " - proposed"
    xgb = xgb_models[args.target_mode]

    for name, p in preds.items():
        results[name] = metrics(y_te, p)
    results[PROP_LABEL] = results.pop(PROPOSED)

    if args.sarima:
        print("Fitting SARIMA (slow)...")
        sp, sy = sarima_baseline(train_full[args.target], test[args.target])
        results["SARIMA (first 168h of test)"] = metrics(sy, sp)
        results["XGBoost (same 168h window)"] = metrics(sy, preds[PROPOSED][:168])

    res_df = pd.DataFrame(results).T.round(3).sort_values("MAE")
    res_df.to_csv(out / "results_table.csv")
    print("\n=== TEST RESULTS ===\n", res_df.to_string())

    # 4. walk-forward cross-validation (XGBoost) ---------------------------------------
    X_all, y_all = feat[features], feat[args.target]
    n_splits = 5
    ts_size = min(24 * 180, len(X_all) // (n_splits + 1))
    rows = []
    for k, (tr, te) in enumerate(TimeSeriesSplit(n_splits=n_splits, test_size=ts_size).split(X_all), 1):
        best_n = max((getattr(xgb, "best_iteration", None) or 300), 50)
        m = XGBRegressor(n_estimators=best_n, learning_rate=0.05, max_depth=6,
                         subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42)
        rel = args.target_mode == "ratio"
        b_tr = X_all["roll_mean_7d"].iloc[tr] if rel else 1.0
        b_te = X_all["roll_mean_7d"].iloc[te].to_numpy() if rel else 1.0
        m.fit(X_all.iloc[tr], y_all.iloc[tr] / b_tr)
        r = metrics(y_all.iloc[te], m.predict(X_all.iloc[te]) * b_te)
        r["fold"] = k
        rows.append(r)
    cv = pd.DataFrame(rows).set_index("fold").round(3)
    cv.loc["mean"] = cv.mean().round(3)
    cv.loc["std"] = cv.iloc[:-1].std().round(3)
    cv.to_csv(out / "walk_forward_cv.csv")
    print("\n=== WALK-FORWARD CV (XGBoost) ===\n", cv.to_string())

    # 5. error analysis, importance, SHAP, plots ---------------------------------------
    error_analysis(y_te, preds[PROPOSED], out)

    imp = pd.Series(xgb.feature_importances_, index=features).sort_values()
    imp.plot.barh(figsize=(7, 5), title="XGBoost feature importance")
    plt.tight_layout(); plt.savefig(out / "feature_importance.png", dpi=150); plt.close()

    try:
        import shap

        sample = X_te.sample(min(2000, len(X_te)), random_state=0)
        sv = shap.TreeExplainer(xgb)(sample)
        shap.summary_plot(sv, sample, show=False)
        plt.tight_layout(); plt.savefig(out / "shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()
    except Exception as e:
        print("SHAP skipped:", e)

    dfp = pd.DataFrame({"Actual": y_te.to_numpy(), "XGBoost": preds[PROPOSED],
                        "Persistence (last week)": preds["Persistence (same hour last week)"]},
                       index=test.index)
    t0 = dfp["Actual"].idxmax().floor("D") - pd.Timedelta(days=3)  # 7-day window around the peak
    seg = dfp.loc[t0: t0 + pd.Timedelta(days=7)].asfreq("60min")  # missing hours -> gaps, not straight lines
    plt.figure(figsize=(12, 4))
    plt.plot(seg.index, seg["Actual"], label="Actual")
    plt.plot(seg.index, seg["XGBoost"], label="XGBoost", alpha=0.85)
    plt.plot(seg.index, seg["Persistence (last week)"], label="Persistence (last week)", alpha=0.5, ls="--")
    plt.legend(); plt.ylabel("Demand (MW)"); plt.title("Actual vs predicted - week around the test-set peak")
    plt.tight_layout(); plt.savefig(out / "actual_vs_predicted.png", dpi=150); plt.close()

    spectral_analysis(data[args.target], out)

    # 6. save model bundle for the app --------------------------------------------------
    bundle = {"model": xgb, "features": features, "horizon": args.horizon, "target": args.target,
              "country": args.country, "uses_weather": weather is not None,
              "metrics": results[PROP_LABEL], "target_mode": args.target_mode}
    with open(out / "xgboost_model.pkl", "wb") as f:
        pickle.dump(bundle, f)
    root_model = Path(__file__).resolve().parent / "xgboost_model.pkl"
    with open(root_model, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\nDone. Saved artifacts in ./{out}/ and updated {root_model.name}")

if __name__ == "__main__":
    main()