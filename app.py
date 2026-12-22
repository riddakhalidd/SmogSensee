from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from prepare import aqi_category, pm25_to_aqi

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Live functions are imported from the separate script shared earlier.
try:
    import live_predict as lp
    LIVE_AVAILABLE = True
    LIVE_IMPORT_ERROR = None
except Exception as exc:  # keep historical/offline mode usable if live dependencies are missing
    lp = None
    LIVE_AVAILABLE = False
    LIVE_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="SmogSense | Lahore Air Quality Forecast",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PKT = ZoneInfo("Asia/Karachi")
DATA_PATH = Path("data/model_table.csv")
RESULTS_PATH = Path("outputs/results_table.csv")
MODELS_DIR = Path("outputs/models")
FI_IMAGE = Path("outputs/10_feature_importance.png")
LIVE_LOG_PATH = Path("outputs/live_forecasts.csv")
TARGET = "target_pm25_tomorrow"
BASELINE_NAME = "Baseline (tomorrow = today)"
DEFAULT_SENSOR_ID = 14671552  # OpenAQ PM2.5 sensor
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

CATEGORY_INFO = {
    "Good": ("#198754", "Air quality is satisfactory. Normal outdoor activities are generally safe."),
    "Moderate": ("#b7860b", "Acceptable air quality. Very sensitive people should limit prolonged heavy outdoor exertion."),
    "Unhealthy for Sensitive": ("#d46a1f", "Children, older adults, and people with heart or lung conditions should reduce prolonged outdoor exertion."),
    "Unhealthy for Sensitive Groups": ("#d46a1f", "Children, older adults, and people with heart or lung conditions should reduce prolonged outdoor exertion."),
    "Unhealthy": ("#c9362b", "Reduce prolonged or heavy outdoor exertion. Consider an appropriate particulate respirator outdoors."),
    "Very Unhealthy": ("#7e3fa0", "Avoid outdoor exercise, reduce exposure, and follow local public-health guidance."),
    "Hazardous": ("#7a1624", "Severe air-quality conditions. Avoid outdoor exposure and follow local emergency/public-health guidance."),
}

st.markdown(
    """
    <style>
      .block-container {max-width: 1320px; padding-top: 1.6rem; padding-bottom: 3rem;}
      [data-testid="stAppViewContainer"] {background: #f5f7fb;}
      [data-testid="stSidebar"] {background: #eef2f7;}
      h1, h2, h3 {color: #17243a;}
      div[data-testid="stMetric"] {background: white; border: 1px solid #e1e7ef; padding: 14px 16px; border-radius: 12px;}
      div[data-testid="stMetricLabel"] {color: #53647a;}
      div[data-testid="stMetricValue"] {color: #17243a;}
      div.stButton > button {border-radius: 9px; font-weight: 600; min-height: 2.6rem;}
      div[data-testid="stTabs"] button {font-weight: 600;}
      .ss-note {color:#58677c; font-size:0.9rem;}
      .ss-card {background:white; border:1px solid #e1e7ef; border-radius:12px; padding:16px 18px;}
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Data/model loading
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data() -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    feats = [c for c in df.columns if c not in ("date", TARGET, "split")]
    res = pd.read_csv(RESULTS_PATH, index_col="model")
    return df, feats, res


@st.cache_resource(show_spinner=False)
def load_model(model_name: str):
    return joblib.load(MODELS_DIR / f"{model_name}.joblib")


def get_metric(res: pd.DataFrame, model_name: str, candidates: tuple[str, ...]) -> float | None:
    if model_name not in res.index:
        return None
    for col in candidates:
        if col in res.columns and pd.notna(res.loc[model_name, col]):
            return float(res.loc[model_name, col])
    return None


def predict_pm25(model, row: pd.Series, feats: list[str]) -> float:
    x = pd.DataFrame([[float(row[c]) for c in feats]], columns=feats)
    return max(0.0, float(model.predict(x)[0]))


def deg_to_compass(deg: float) -> str:
    if pd.isna(deg):
        return "?"
    return COMPASS[int(((float(deg) + 22.5) % 360) // 45)]


def vec_to_deg(sin_val: float, cos_val: float) -> float:
    return float((np.degrees(np.arctan2(sin_val, cos_val)) + 360.0) % 360.0)


def month_slice(df: pd.DataFrame, month_num: int) -> pd.DataFrame:
    return df[pd.to_datetime(df["date"]).dt.month == month_num]


# -----------------------------------------------------------------------------
# What-if feature updates (used by Historical Explorer)
# -----------------------------------------------------------------------------
def detect_rolling_scale(df: pd.DataFrame, base_col: str, roll_col: str, window: int) -> float:
    """Return 1 for rolling sums, otherwise 1/window for rolling means."""
    if base_col not in df.columns or roll_col not in df.columns:
        return 1.0 / window
    base_mean = pd.to_numeric(df[base_col], errors="coerce").mean()
    roll_mean = pd.to_numeric(df[roll_col], errors="coerce").mean()
    if pd.notna(base_mean) and base_mean > 0 and pd.notna(roll_mean) and roll_mean > 1.8 * base_mean:
        return 1.0
    return 1.0 / window


def build_whatif_row(
    base_row: pd.Series,
    df: pd.DataFrame,
    pm25: float,
    temp: float,
    humidity: float,
    precip: float,
    wind_speed: float,
    wind_deg: float,
    fires_200: int,
) -> pd.Series:
    """Update the selected historical day's engineered features consistently."""
    row = base_row.copy().astype(float)

    # PM2.5 and rolling averages. Prior-day lag values stay unchanged.
    delta_pm = pm25 - float(row["pm25_today"])
    row["pm25_today"] = pm25
    row["pm25_mean3"] = max(0.0, float(row["pm25_mean3"]) + delta_pm / 3.0)
    row["pm25_mean7"] = max(0.0, float(row["pm25_mean7"]) + delta_pm / 7.0)

    # Weather fields derived from the changed mean temperature.
    delta_t = temp - float(row["temp_mean"])
    row["temp_mean"] = temp
    row["temp_min"] = float(row["temp_min"]) + delta_t
    row["temp_max"] = float(row["temp_max"]) + delta_t
    row["temp_change"] = float(row["temp_change"]) + delta_t
    row["dew_point_mean"] = min(float(row["dew_point_mean"]) + 0.4 * delta_t, temp)
    row["humidity_mean"] = humidity
    row["precip_sum"] = precip

    delta_w = wind_speed - float(row["wind_speed_mean"])
    row["wind_speed_mean"] = wind_speed
    row["wind_speed_max"] = max(wind_speed, float(row["wind_speed_max"]) + delta_w)
    angle = np.radians(wind_deg)
    row["wind_dir_sin"] = float(np.sin(angle))
    row["wind_dir_cos"] = float(np.cos(angle))

    # Fire counts and their rolling features.
    old_fires_200 = float(row["fires_200km"])
    delta_f = float(fires_200) - old_fires_200
    s200_3 = detect_rolling_scale(df, "fires_200km", "fires_200km_3d", 3)
    s300_3 = detect_rolling_scale(df, "fires_300km", "fires_300km_3d", 3)
    s300_7 = detect_rolling_scale(df, "fires_300km", "fires_300km_7d", 7)
    row["fires_200km"] = float(fires_200)
    row["fires_100km"] = min(float(row["fires_100km"]), float(fires_200))
    row["fires_300km"] = max(float(fires_200), float(row["fires_300km"]) + delta_f)
    row["fires_200km_3d"] = max(0.0, float(row["fires_200km_3d"]) + delta_f * s200_3)
    row["fires_300km_3d"] = max(0.0, float(row["fires_300km_3d"]) + delta_f * s300_3)
    row["fires_300km_7d"] = max(0.0, float(row["fires_300km_7d"]) + delta_f * s300_7)
    if old_fires_200 > 0:
        row["frp_sum"] = max(0.0, float(row["frp_sum"]) * fires_200 / old_fires_200)
    elif fires_200 == 0:
        row["frp_sum"] = 0.0
    return row


# -----------------------------------------------------------------------------
# Live forecast helpers
# -----------------------------------------------------------------------------
def infer_live_conventions(df: pd.DataFrame) -> dict:
    if LIVE_AVAILABLE and hasattr(lp, "infer_feature_conventions"):
        return lp.infer_feature_conventions(df)
    return {
        "fires_300_3d_sum": False,
        "fires_300_7d_sum": False,
        "fires_200_3d_sum": False,
        "pm25_roll_includes_today": True,
    }


def save_live_log(rows: list[dict]) -> None:
    LIVE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_rows = pd.DataFrame(rows)
    if LIVE_LOG_PATH.exists():
        old_rows = pd.read_csv(LIVE_LOG_PATH)
        combined = pd.concat([old_rows, new_rows], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["sensor_id", "base_date", "model"], keep="last"
        )
    else:
        combined = new_rows
    combined.to_csv(LIVE_LOG_PATH, index=False)


def fetch_live_bundle(
    sensor_id: int,
    include_partial_today: bool,
    df_history: pd.DataFrame,
    feats: list[str],
    model_names: list[str],
) -> dict:
    """Fetch recent real-world inputs, create training-aligned features, and predict."""
    if not LIVE_AVAILABLE:
        raise RuntimeError(f"live_predict.py could not be imported: {LIVE_IMPORT_ERROR}")

    now_pkt = datetime.now(PKT)
    today = now_pkt.date()

    aqi_df, hours_note = lp.fetch_openaq_recent(sensor_id, today, days_back=14)
    if aqi_df.empty:
        raise RuntimeError(f"OpenAQ returned no valid PM2.5 readings for sensor {sensor_id}.")

    aqi_df = aqi_df.sort_values("date").reset_index(drop=True)
    if include_partial_today:
        latest = aqi_df.iloc[-1]
    else:
        complete = aqi_df[~aqi_df["is_partial"].fillna(False)]
        latest = complete.iloc[-1] if not complete.empty else aqi_df.iloc[-1]

    base_date = pd.Timestamp(latest["date"]).date()
    forecast_date = base_date + timedelta(days=1)
    age_days = (today - base_date).days
    coverage = float(latest["coverage_pct"]) if pd.notna(latest["coverage_pct"]) else None
    is_partial = bool(latest["is_partial"]) if pd.notna(latest["is_partial"]) else False

    weather_df = lp.fetch_weather_recent(days_back=14)
    fires_df, fires_ok = lp.fetch_fires_recent(base_date, days_back=10)
    conventions = infer_live_conventions(df_history)

    def features_for(day: date, aqi: pd.DataFrame, fires: pd.DataFrame):
        """Build the model input for one day. Returns (daily table, input row, notes)."""
        merged = lp.build_daily_features(aqi, weather_df, fires, conventions, day)
        if merged.empty:
            raise RuntimeError("No merged daily inputs were produced for the selected base date.")

        # Fail clearly if the live pipeline does not create the exact training columns.
        missing_features = [c for c in feats if c not in merged.columns]
        if missing_features:
            raise RuntimeError(
                "Live feature columns do not match the trained model. Missing: "
                + ", ".join(missing_features)
            )

        row = merged.iloc[-1][feats].astype(float)
        missing_values = row[row.isna()].index.tolist()
        if "pm25_today" in missing_values:
            raise RuntimeError("The latest live PM2.5 value is missing; a forecast cannot be generated.")

        # Fill other missing inputs with historical values from the same calendar month.
        month_data = month_slice(df_history, day.month)
        notes = []
        for column in missing_values:
            value = float(month_data[column].median()) if column in month_data.columns and not month_data.empty else np.nan
            if pd.isna(value):
                value = float(df_history[column].median()) if column in df_history.columns else np.nan
            if pd.isna(value):
                raise RuntimeError(f"Cannot safely fill missing feature '{column}'.")
            row[column] = value
            notes.append(f"{column} = {value:.2f}")
        return merged, row, notes

    merged, live_row, filled_notes = features_for(base_date, aqi_df, fires_df)

    # If the last complete day is yesterday, forecast in two steps:
    #   step 1: yesterday's reading -> estimate today
    #   step 2: today's estimate    -> forecast tomorrow
    two_steps = age_days == 1
    if two_steps:
        forecast_date = today + timedelta(days=1)
        # Today's satellite passes are not complete either, so reuse yesterday's fire counts.
        yesterday_fires = fires_df[pd.to_datetime(fires_df["date"]) == pd.Timestamp(base_date)]
        fires_with_today = pd.concat(
            [fires_df, yesterday_fires.assign(date=pd.Timestamp(today))], ignore_index=True
        )
        measured = aqi_df[pd.to_datetime(aqi_df["date"]) <= pd.Timestamp(base_date)]

    predictions = []
    run_time = now_pkt.strftime("%Y-%m-%d %H:%M")
    current_pm = float(live_row["pm25_today"])

    for name in model_names:
        model = load_model(name)
        model_row, estimate = live_row, None
        predicted_pm = max(0.0, predict_pm25(model, model_row, feats))
        if two_steps:
            estimate = predicted_pm  # step 1: this is today's estimate
            today_row = pd.DataFrame([{"date": pd.Timestamp(today), "pm25": estimate}])
            _, model_row, _ = features_for(
                today, pd.concat([measured, today_row], ignore_index=True), fires_with_today
            )
            predicted_pm = max(0.0, predict_pm25(model, model_row, feats))  # step 2: tomorrow
        predicted_aqi = int(pm25_to_aqi(predicted_pm))
        predictions.append({
            "model": name,
            "pred_pm25": predicted_pm,
            "pred_aqi": predicted_aqi,
            "category": aqi_category(predicted_aqi),
            "test_rmse": get_metric_placeholder(name),
            "today_estimate": estimate,
            "row": model_row,
        })

    log_rows = []
    for item in predictions:
        log_rows.append({
            "run_pkt": run_time,
            "sensor_id": sensor_id,
            "base_date": base_date.isoformat(),
            "forecast_date": forecast_date.isoformat(),
            "coverage_pct": coverage if coverage is not None else np.nan,
            "is_partial": is_partial,
            "fires_api_ok": bool(fires_ok),
            "model": item["model"],
            "pm25_today": round(current_pm, 2),
            "pred_pm25": round(item["pred_pm25"], 2),
            "pred_aqi": item["pred_aqi"],
            "pred_category": item["category"],
        })
    save_live_log(log_rows)

    return {
        "run_time": run_time,
        "sensor_id": sensor_id,
        "today": today,
        "base_date": base_date,
        "forecast_date": forecast_date,
        "age_days": age_days,
        "two_steps": two_steps,
        "measured_pm": current_pm,
        "coverage": coverage,
        "is_partial": is_partial,
        "hours_note": hours_note,
        "fires_ok": bool(fires_ok),
        "merged": merged,
        "row": live_row,
        "filled_notes": filled_notes,
        "predictions": predictions,
    }


def get_metric_placeholder(model_name: str) -> float | None:
    # Kept as a tiny helper so the prediction loop does not depend on UI state.
    if model_name not in res_df_global.index:
        return None
    value = res_df_global.loc[model_name, "rmse_test"] if "rmse_test" in res_df_global.columns else np.nan
    return float(value) if pd.notna(value) else None


# -----------------------------------------------------------------------------
# Load required historical artifacts
# -----------------------------------------------------------------------------
for required_path in (DATA_PATH, RESULTS_PATH):
    if not required_path.exists():
        st.error(f"Missing required file: `{required_path}`. Run `prepare.py` and `train.py` first.")
        st.stop()

try:
    df, feats, res = load_data()
except Exception as exc:
    st.error(f"Could not load project data: {type(exc).__name__}: {exc}")
    st.stop()

res_df_global = res  # read by the live prediction helper
ml_names = [name for name in res.index if name != BASELINE_NAME and (MODELS_DIR / f"{name}.joblib").exists()]
if not ml_names:
    st.error(f"No trained model files found in `{MODELS_DIR}`. Run `train.py` first.")
    st.stop()

if "rmse_val" in res.columns:
    best_model_name = str(res.loc[ml_names, "rmse_val"].astype(float).idxmin())
else:
    best_model_name = ml_names[0]

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("🌫️ SmogSense")
    st.caption("Lahore air-quality forecasting")
    selected_model_name = st.selectbox(
        "Forecasting model",
        ml_names,
        index=ml_names.index(best_model_name),
        format_func=lambda name: f"{name}  ★ Best (validation)" if name == best_model_name else name,
    )
    active_model = load_model(selected_model_name)

    st.divider()
    st.markdown("**Historical model performance**")
    val_rmse = get_metric(res, selected_model_name, ("rmse_val",))
    test_rmse = get_metric(res, selected_model_name, ("rmse_test",))
    winter_rmse = get_metric(res, selected_model_name, ("rmse_test_winter",))
    if val_rmse is not None:
        st.metric("Validation RMSE", f"{val_rmse:.2f} µg/m³")
    if test_rmse is not None:
        st.metric("Historical test RMSE", f"{test_rmse:.2f} µg/m³")
    if winter_rmse is not None:
        st.metric("Historical winter RMSE", f"{winter_rmse:.2f} µg/m³")
    st.caption("These are historical evaluation metrics, not guaranteed live forecast intervals.")

    st.divider()
    st.markdown("**Live connection status**")
    st.write(f"OpenAQ API key: {'✅ Configured' if os.getenv('OPENAQ_API_KEY') else '⚠️ Not detected'}")
    st.write(f"NASA FIRMS key: {'✅ Configured' if os.getenv('FIRMS_MAP_KEY') else '⚠️ Not detected'}")
    if not LIVE_AVAILABLE:
        st.warning("Live mode unavailable. Check that `live_predict.py` and its dependencies are in the project environment.")

# -----------------------------------------------------------------------------
# Dashboard header
# -----------------------------------------------------------------------------
st.title("SmogSense — Lahore Air Quality Forecast")
st.caption(
    "Historical model evaluation (2019–2025) and next-day inference using saved models. "
    "Live forecasts use recent Lahore observations; no model retraining is performed."
)

# Three clear modes: live, historical/what-if, and model insights.
tab_live, tab_history, tab_models = st.tabs([
    "⚡ Live 2026 Forecast",
    "📅 Historical Explorer & What-If",
    "📊 Models & Insights",
])

# -----------------------------------------------------------------------------
# TAB 1 — LIVE 2026 FORECAST
# -----------------------------------------------------------------------------
with tab_live:
    st.subheader("Live next-day PM2.5 forecast")
    st.write(
        "Fetches recent PM2.5 readings from OpenAQ, weather from Open-Meteo, and "
        "satellite fire hotspots from NASA FIRMS. The saved models are used as-is; they are not retrained."
    )

    settings_col1, settings_col2, settings_col3 = st.columns([1.2, 1.2, 2.0])
    with settings_col1:
        sensor_id = st.number_input(
            "OpenAQ PM2.5 sensor ID",
            min_value=1,
            value=DEFAULT_SENSOR_ID,
            step=1,
            help="Default OpenAQ sensor ID: 14671552.",
        )
    with settings_col2:
        include_partial_today = st.checkbox(
            "Allow partial reading for today",
            value=False,
            help="Uses today's running mean when a complete daily average is not yet available. Forecast will be marked preliminary.",
        )
    with settings_col3:
        st.caption("Default sensor: OpenAQ ID 14671552. Training data used the US Diplomatic Post reference monitor, so minor calibration differences may affect live accuracy.")

    fetch_live = st.button(
        "Fetch live data & generate tomorrow's forecast",
        type="primary",
        disabled=not LIVE_AVAILABLE,
        use_container_width=False,
    )

    if fetch_live:
        with st.spinner("Fetching OpenAQ, Open-Meteo and NASA FIRMS data..."):
            try:
                bundle = fetch_live_bundle(
                    int(sensor_id), include_partial_today, df, feats, ml_names
                )
                st.session_state["smogsense_live_bundle"] = bundle
            except SystemExit as exc:
                st.error(f"Live fetch stopped: {exc}")
                st.session_state.pop("smogsense_live_bundle", None)
            except Exception as exc:
                st.error(f"Live forecast could not be generated: {type(exc).__name__}: {exc}")
                st.session_state.pop("smogsense_live_bundle", None)

    bundle = st.session_state.get("smogsense_live_bundle")
    if bundle is not None:
        age_days = bundle["age_days"]
        base_date = bundle["base_date"]
        forecast_date = bundle["forecast_date"]
        coverage = bundle["coverage"]
        coverage_text = f"{coverage:.1f}%" if coverage is not None else "not reported"

        if age_days >= 2:
            st.warning(
                f"Latest valid PM2.5 reading is {age_days} days old ({base_date}). "
                f"This forecast is for {forecast_date}, so it is NOT a forecast for tomorrow relative to today."
            )
        elif bundle["is_partial"] and not bundle["two_steps"]:
            st.warning(
                f"Using a partial-day PM2.5 reading for {base_date} ({coverage_text} coverage). "
                f"Treat the {forecast_date} forecast as preliminary."
            )
        elif age_days == 1:
            st.info(
                f"Today ({bundle['today']:%d %b}) is not complete yet, so the forecast has two steps: "
                f"yesterday's full reading ({base_date:%d %b}, {coverage_text} coverage) gives an estimate for today, "
                f"and that estimate gives the forecast for {forecast_date:%d %b}."
            )
        else:
            st.success(
                f"Fresh PM2.5 reading date: {base_date} ({coverage_text} coverage). "
                f"Forecast target: {forecast_date}."
            )

        if not bundle["fires_ok"]:
            st.warning("NASA FIRMS data could not be retrieved. Fire features may use fallback values; check FIRMS_MAP_KEY and do not interpret this as zero actual fires.")
        if bundle["hours_note"]:
            st.caption(f"OpenAQ note: {bundle['hours_note']}")

        model_predictions = bundle["predictions"]
        selected_prediction = next(
            (p for p in model_predictions if p["model"] == selected_model_name),
            model_predictions[0],
        )
        live_row = selected_prediction["row"]
        pred_pm = float(selected_prediction["pred_pm25"])
        pred_aqi = int(selected_prediction["pred_aqi"])
        pred_category = selected_prediction["category"]
        category_color, advisory = CATEGORY_INFO.get(
            pred_category, ("#555555", "Follow local air-quality advisories.")
        )

        st.markdown(f"### Forecast for {forecast_date.strftime('%A, %d %B %Y')}")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"Forecast PM2.5 ({forecast_date:%d %b})", f"{pred_pm:.1f} µg/m³")
        k2.metric(f"Forecast US AQI ({forecast_date:%d %b})", f"{pred_aqi}")
        if bundle["two_steps"]:
            k3.metric(f"Estimated PM2.5 today ({bundle['today']:%d %b})", f"{selected_prediction['today_estimate']:.1f} µg/m³")
        else:
            k3.metric("Reading age", f"{age_days} day(s)")
        k4.metric(f"Last measured PM2.5 ({base_date:%d %b})", f"{bundle['measured_pm']:.1f} µg/m³")
        st.markdown(
            f"<div style='background:{category_color};color:white;padding:12px 16px;border-radius:9px;display:inline-block;font-weight:700;'>"
            f"{pred_category}</div>",
            unsafe_allow_html=True,
        )
        st.info(f"**Health advisory:** {advisory}")
        st.caption(
            f"Selected model: {selected_model_name}. Historical test RMSE: "
            f"{test_rmse:.2f} µg/m³ for a one-day forecast (reference only; a two-step forecast is less certain)."
            if test_rmse is not None else f"Selected model: {selected_model_name}."
        )

        st.markdown("#### Predictions from all trained models")
        pred_table_rows = []
        for item in model_predictions:
            rmse = get_metric(res, item["model"], ("rmse_test",))
            pred_table_rows.append({
                "Model": item["model"],
                "Predicted PM2.5 (µg/m³)": round(float(item["pred_pm25"]), 2),
                "Predicted US AQI": int(item["pred_aqi"]),
                "Category": item["category"],
                "Historical test RMSE": round(rmse, 2) if rmse is not None else np.nan,
                "Best by validation": "★" if item["model"] == best_model_name else "",
            })
        st.dataframe(pd.DataFrame(pred_table_rows), use_container_width=True, hide_index=True)

        st.markdown("#### Recent input data")
        merged_recent = bundle["merged"].tail(7).copy()
        show_columns = [
            c for c in [
                "date", "pm25", "temp_mean", "humidity_mean", "precip_sum",
                "wind_speed_mean", "wind_dir_deg", "fires_200km", "fires_300km", "frp_sum",
            ] if c in merged_recent.columns
        ]
        display_recent = merged_recent[show_columns].copy()
        if "wind_dir_deg" in display_recent.columns:
            display_recent["wind direction"] = display_recent["wind_dir_deg"].apply(deg_to_compass)
            display_recent = display_recent.drop(columns=["wind_dir_deg"])
        st.dataframe(display_recent.round(2), use_container_width=True, hide_index=True)

        with st.expander("Inspect all model input features"):
            feature_view = pd.DataFrame({
                "Feature": feats,
                "Value": [round(float(live_row[c]), 4) for c in feats],
            })
            st.dataframe(feature_view, use_container_width=True, hide_index=True)
            if bundle["filled_notes"]:
                st.warning("Some missing non-PM2.5 features were filled with historical same-month medians: " + "; ".join(bundle["filled_notes"]))
            else:
                st.success("No missing model features needed median filling.")

        st.caption(
            f"Data fetched: {bundle['run_time']} PKT · Sensor ID: {bundle['sensor_id']} · "
            f"Training sensor: US Diplomatic Post · Live sensor: Burki Rd Paragon B LHE."
        )
    else:
        st.info("No live forecast has been fetched in this session yet. Press the button above to retrieve current inputs and generate a forecast.")

    if LIVE_LOG_PATH.exists():
        with st.expander("Saved live forecast history"):
            log_df = pd.read_csv(LIVE_LOG_PATH)
            if not log_df.empty:
                st.dataframe(log_df.sort_values("run_pkt", ascending=False), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download live_forecasts.csv",
                    data=log_df.to_csv(index=False).encode("utf-8"),
                    file_name="live_forecasts.csv",
                    mime="text/csv",
                )

# -----------------------------------------------------------------------------
# TAB 2 — HISTORICAL EXPLORER + WHAT-IF
# -----------------------------------------------------------------------------
with tab_history:
    st.subheader("Historical next-day prediction and What-If simulator")
    st.write("Select a day from the historical train, validation, or test split. The model predicts the following day's PM2.5 using the saved historical feature row.")

    available_splits = [s for s in ("test", "val", "train") if s in df["split"].dropna().unique()]
    h1, h2 = st.columns([1, 2])
    with h1:
        split_choice = st.selectbox(
            "Dataset split",
            available_splits,
            index=0,
            format_func=lambda s: {
                "test": "Test (May 2024 – March 2025)",
                "val": "Validation (May 2023 – April 2024)",
                "train": "Training (May 2019 – April 2023)",
            }.get(s, s),
        )

    split_df = df[df["split"] == split_choice].sort_values("date").reset_index(drop=True)
    if split_df.empty:
        st.warning("No records are available in this split.")
    else:
        with h2:
            date_values = split_df["date"].dt.strftime("%Y-%m-%d").tolist()
            chosen_date_str = st.selectbox(
                "Forecast base date",
                date_values,
                index=len(date_values) - 1,
                help="The model predicts the next calendar day's PM2.5.",
            )

        base_record = split_df.loc[split_df["date"].dt.strftime("%Y-%m-%d") == chosen_date_str].iloc[0]
        base_row = base_record[feats].astype(float)
        target_date = (base_record["date"] + pd.Timedelta(days=1)).date()
        base_pm = float(base_row["pm25_today"])
        base_temp = float(base_row["temp_mean"])
        base_humidity = float(base_row["humidity_mean"])
        base_precip = float(base_row["precip_sum"])
        base_wind = float(base_row["wind_speed_mean"])
        base_wind_dir = vec_to_deg(base_row["wind_dir_sin"], base_row["wind_dir_cos"])
        base_fires = int(max(0, round(float(base_row["fires_200km"]))))
        fires_max = max(300, int(np.ceil(df["fires_200km"].max() / 10.0) * 10))

        st.markdown("#### What-If controls")
        st.caption("Adjust today's inputs to see how the selected model's next-day forecast changes. These sliders simulate scenarios; they are not live readings.")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            pm25_value = st.slider("Today's PM2.5 (µg/m³)", 0.0, 650.0, float(np.clip(base_pm, 0, 650)), 1.0, key=f"hist_pm_{split_choice}_{chosen_date_str}")
            humidity_value = st.slider("Humidity (%)", 0.0, 100.0, float(np.clip(base_humidity, 0, 100)), 1.0, key=f"hist_hum_{split_choice}_{chosen_date_str}")
        with c2:
            temp_value = st.slider("Mean temperature (°C)", 0.0, 48.0, float(np.clip(round(base_temp * 2) / 2, 0, 48)), 0.5, key=f"hist_temp_{split_choice}_{chosen_date_str}")
            precip_value = st.slider("Rainfall (mm)", 0.0, 60.0, float(np.clip(round(base_precip * 2) / 2, 0, 60)), 0.5, key=f"hist_rain_{split_choice}_{chosen_date_str}")
        with c3:
            wind_value = st.slider("Mean wind speed (km/h)", 0.0, 35.0, float(np.clip(round(base_wind * 2) / 2, 0, 35)), 0.5, key=f"hist_wind_{split_choice}_{chosen_date_str}")
            wind_dir_value = st.slider("Wind direction (°)", 0, 355, int(round(base_wind_dir / 5) * 5) % 360, 5, key=f"hist_wdir_{split_choice}_{chosen_date_str}")
        with c4:
            fires_value = st.slider("Fire hotspots within 200 km", 0, fires_max, int(np.clip(base_fires, 0, fires_max)), 1, key=f"hist_fires_{split_choice}_{chosen_date_str}")
            st.metric("Base day", chosen_date_str)
            st.metric("Forecast date", target_date.strftime("%Y-%m-%d"))

        # Compare against the slider defaults (which are snapped to slider steps),
        # not the raw historical values. This prevents a false What-If state on load.
        default_pm = float(np.clip(round(base_pm), 0, 650))
        default_temp = float(np.clip(round(base_temp * 2) / 2, 0, 48))
        default_humidity = float(np.clip(round(base_humidity), 0, 100))
        default_precip = float(np.clip(round(base_precip * 2) / 2, 0, 60))
        default_wind = float(np.clip(round(base_wind * 2) / 2, 0, 35))
        default_wind_dir = int(round(base_wind_dir / 5) * 5) % 360
        default_fires = int(np.clip(base_fires, 0, fires_max))
        changed = any([
            abs(pm25_value - default_pm) > 1e-6,
            abs(temp_value - default_temp) > 1e-6,
            abs(humidity_value - default_humidity) > 1e-6,
            abs(precip_value - default_precip) > 1e-6,
            abs(wind_value - default_wind) > 1e-6,
            wind_dir_value != default_wind_dir,
            fires_value != default_fires,
        ])

        pred_base = predict_pm25(active_model, base_row, feats)
        if changed:
            scenario_row = build_whatif_row(
                base_row, df, pm25_value, temp_value, humidity_value,
                precip_value, wind_value, float(wind_dir_value), fires_value,
            )
            pred_final = predict_pm25(active_model, scenario_row, feats)
        else:
            scenario_row = base_row.copy()
            pred_final = pred_base

        pred_aqi = int(pm25_to_aqi(pred_final))
        pred_category = aqi_category(pred_aqi)
        color, advisory = CATEGORY_INFO.get(pred_category, ("#555555", "Follow local air-quality advisories."))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted next-day PM2.5", f"{pred_final:.1f} µg/m³", delta=f"{pred_final - pred_base:+.1f} vs original" if changed else None)
        m2.metric("Predicted US AQI", str(pred_aqi))
        m3.metric("Category", pred_category)
        if changed:
            m4.metric("Original forecast", f"{pred_base:.1f} µg/m³")
        else:
            actual_next = float(base_record[TARGET])
            m4.metric("Actual next-day PM2.5", f"{actual_next:.1f} µg/m³", delta=f"{pred_base - actual_next:+.1f} prediction error", delta_color="off")

        st.markdown(
            f"<div style='background:{color};color:white;padding:12px 16px;border-radius:9px;display:inline-block;font-weight:700;'>"
            f"{pred_category}</div>",
            unsafe_allow_html=True,
        )
        st.info(f"**Health advisory:** {advisory}")
        if not changed:
            actual_aqi = int(pm25_to_aqi(actual_next))
            st.caption(f"Historical actual next-day value: {actual_next:.1f} µg/m³ · Actual US AQI: {actual_aqi} · Prediction error: {pred_base - actual_next:+.1f} µg/m³")

        st.markdown("#### Active scenario inputs")
        st.write(
            f"PM2.5: **{pm25_value:.1f} µg/m³** · Temperature: **{temp_value:.1f} °C** · "
            f"Humidity: **{humidity_value:.0f}%** · Rainfall: **{precip_value:.1f} mm** · "
            f"Wind: **{wind_value:.1f} km/h ({deg_to_compass(wind_dir_value)})** · "
            f"Fire hotspots ≤200 km: **{fires_value}**"
        )

        with st.expander("Inspect the 29 model features"):
            feature_row = pd.DataFrame({"Feature": feats, "Value": [round(float(scenario_row[c]), 4) for c in feats]})
            st.dataframe(feature_row, use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------------
# TAB 3 — MODEL COMPARISON / FEATURE IMPORTANCE
# -----------------------------------------------------------------------------
with tab_models:
    st.subheader("Model comparison")
    st.caption("Historical performance on the chronological validation and test sets. Live forecasts do not change these metrics.")
    display_columns = [
        "rmse_train", "rmse_val", "rmse_test", "rmse_test_winter",
        "mae_test", "r2_test", "category_acc_test",
        "train_time_s", "infer_us_per_row", "size_kb",
    ]
    available_columns = [c for c in display_columns if c in res.columns]
    if available_columns:
        table = res[available_columns].copy()
        table.columns = [
            {
                "rmse_train": "Train RMSE",
                "rmse_val": "Validation RMSE",
                "rmse_test": "Test RMSE",
                "rmse_test_winter": "Winter Test RMSE",
                "mae_test": "Test MAE",
                "r2_test": "Test R²",
                "category_acc_test": "Category accuracy",
                "train_time_s": "Fit time (s)",
                "infer_us_per_row": "Inference (µs/row)",
                "size_kb": "Model size (KB)",
            }[c] for c in available_columns
        ]
        st.dataframe(table.round(3), use_container_width=True)
        st.caption(f"Best model selected using validation RMSE: **{best_model_name}**.")
    else:
        st.warning("No recognised model metric columns were found in results_table.csv.")

    st.divider()
    st.subheader("Feature importance")
    if FI_IMAGE.exists():
        st.image(str(FI_IMAGE), caption=f"Permutation feature importance for the selected training run ({best_model_name}).", use_container_width=True)
    else:
        st.info("Feature-importance image not found. Run train.py to generate outputs/10_feature_importance.png.")

    if LIVE_LOG_PATH.exists():
        with st.expander("Live forecast log"):
            live_history = pd.read_csv(LIVE_LOG_PATH)
            st.dataframe(live_history, use_container_width=True, hide_index=True)
