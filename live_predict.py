"""Optional live 2026 forecast: fetch recent Lahore data and predict TOMORROW's PM2.5 & AQI.

Run from the project root:
    python live_predict.py
    python live_predict.py --sensor 16034748
    python live_predict.py --list

Required project files:
    prepare.py
    data/model_table.csv
    outputs/results_table.csv
    outputs/models/<model_name>.joblib

Required environment variables in .env:
    OPENAQ_API_KEY
Optional:
    FIRMS_MAP_KEY

Live-data policy:
    - Today's data is accepted only when at least 18 distinct hourly readings
      (75% of 24 hours) are available, or OpenAQ reports >=75% daily coverage.
    - If /hours fails, /measurements/hourly is tried as an alternative.
    - If today's data still does not meet the threshold, the script stops.
      It never silently uses yesterday's reading and calls it tomorrow's forecast.

Important:
    The model was trained on the US Diplomatic Post reference monitor, while
    the default live source is an AirGradient sensor. Sensor calibration and
    location differences may affect prediction accuracy.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import date, datetime, timedelta
from io import StringIO
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from prepare import aqi_category, pm25_to_aqi

load_dotenv()

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
PKT = ZoneInfo("Asia/Karachi")
LAHORE_LAT, LAHORE_LON = 31.5497, 74.3436

OPENAQ_URL = "https://api.openaq.org/v3"
DEFAULT_SENSOR_ID = 14671552
MIN_HOURLY_READINGS = 18
MIN_COVERAGE_PCT = 75.0

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
]

FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
FIRMS_AREA = "71.2,28.85,77.5,34.25"  # approximately 300 km around Lahore
FIRMS_SOURCE = "VIIRS_NOAA20_NRT"

DATA_PATH = Path("data/model_table.csv")
RESULTS_PATH = Path("outputs/results_table.csv")
MODELS_DIR = Path("outputs/models")
LOG_PATH = Path("outputs/live_forecasts.csv")
TARGET = "target_pm25_tomorrow"
BASELINE_NAME = "Baseline (tomorrow = today)"
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


# -----------------------------------------------------------------------------
# HTTP and utility helpers
# -----------------------------------------------------------------------------
def http_get(url: str, **kwargs) -> requests.Response:
    """GET with retries for transient network, rate-limit, and server errors."""
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=45, **kwargs)
        except requests.RequestException as exc:
            if attempt == 3:
                raise RuntimeError(
                    f"Request failed after 4 attempts: {type(exc).__name__}: {exc}"
                ) from exc
            wait_seconds = 3 * (attempt + 1)
            print(f"  Network issue ({type(exc).__name__}); retrying in {wait_seconds}s...")
            time.sleep(wait_seconds)
            continue

        if response.status_code == 429 or response.status_code >= 500:
            if attempt == 3:
                return response
            wait_seconds = 5 * (attempt + 1)
            print(
                f"  Server returned HTTP {response.status_code}; "
                f"retrying in {wait_seconds}s..."
            )
            time.sleep(wait_seconds)
            continue

        return response

    raise RuntimeError(f"Could not reach {url}")


def haversine_km(lat, lon, ref_lat=LAHORE_LAT, ref_lon=LAHORE_LON):
    """Calculate distance in km from Lahore's reference coordinates."""
    radius_km = 6371.0
    lat1, lon1 = np.radians(ref_lat), np.radians(ref_lon)
    lat2, lon2 = np.radians(lat), np.radians(lon)
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2.0 * radius_km * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))


def deg_to_compass(deg):
    if pd.isna(deg):
        return "?"
    return COMPASS[int(((float(deg) + 22.5) % 360) // 45)]


def local_midnight_as_iso(day: date) -> str:
    """Return local Lahore midnight with its UTC offset for API date filters."""
    return datetime(day.year, day.month, day.day, tzinfo=PKT).isoformat(timespec="seconds")


def parse_openaq_rows(results) -> pd.DataFrame:
    """Convert OpenAQ period results to Lahore-local hourly/daily timestamps.

    OpenAQ returns both UTC and local period timestamps. We prefer UTC, then
    convert to Asia/Karachi so dates are assigned consistently.
    """
    rows = []
    for item in results or []:
        period = item.get("period") or {}
        dt_from = period.get("datetimeFrom") or {}
        timestamp = dt_from.get("utc") or dt_from.get("local")
        value = item.get("value")
        coverage = (item.get("coverage") or {}).get("percentComplete")
        if timestamp is not None:
            rows.append(
                {
                    "ts_raw": timestamp,
                    "pm25": value,
                    "coverage_pct": coverage,
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=["datetime", "date", "pm25", "coverage_pct"]
        )

    frame = pd.DataFrame(rows)
    timestamps = pd.to_datetime(frame["ts_raw"], errors="coerce", utc=True)
    frame["datetime"] = (
        timestamps.dt.tz_convert("Asia/Karachi").dt.tz_localize(None)
    )
    frame["date"] = frame["datetime"].dt.normalize()
    frame["pm25"] = pd.to_numeric(frame["pm25"], errors="coerce")
    frame["coverage_pct"] = pd.to_numeric(
        frame["coverage_pct"], errors="coerce"
    )

    # Remove invalid or implausible PM2.5 values.
    frame.loc[(frame["pm25"] <= 0) | (frame["pm25"] > 1500), "pm25"] = np.nan
    frame = frame.dropna(subset=["datetime"])

    return frame[["datetime", "date", "pm25", "coverage_pct"]].reset_index(drop=True)


# -----------------------------------------------------------------------------
# OpenAQ sensor discovery and current-day readings
# -----------------------------------------------------------------------------
def list_active_sensors():
    """List PM2.5 sensors reported near Lahore by OpenAQ."""
    api_key = os.getenv("OPENAQ_API_KEY")
    if not api_key:
        sys.exit("Error: OPENAQ_API_KEY not found in .env")

    response = http_get(
        f"{OPENAQ_URL}/locations",
        headers={"X-API-Key": api_key},
        params={
            "coordinates": f"{LAHORE_LAT},{LAHORE_LON}",
            "radius": 25000,
            "parameters_id": 2,
            "limit": 100,
        },
    )

    if response.status_code != 200:
        sys.exit(
            f"OpenAQ error {response.status_code}: {response.text[:250]}"
        )

    rows = []
    for location in response.json().get("results", []):
        first_seen = (location.get("datetimeFirst") or {}).get("utc", "")[:10]
        last_seen = (location.get("datetimeLast") or {}).get("utc", "")[:10]
        for sensor in location.get("sensors", []):
            parameter = (sensor.get("parameter") or {}).get("name", "").lower()
            if parameter == "pm25":
                rows.append(
                    (
                        last_seen,
                        first_seen,
                        sensor.get("id"),
                        location.get("name", "Unknown location"),
                    )
                )

    print("\nLahore PM2.5 sensors (sorted by most recent update):")
    for last_seen, first_seen, sensor_id, name in sorted(rows, reverse=True)[:20]:
        print(
            f"  last {last_seen or 'unknown'} | start {first_seen or 'unknown'} "
            f"| id={sensor_id} | {name}"
        )

    if not rows:
        print("No PM2.5 sensors were returned for the selected Lahore radius.")


def fetch_hourly_today(
    sensor_id: int,
    today_date: date,
    headers: dict,
) -> tuple[pd.DataFrame, str | None]:
    """Try OpenAQ /hours, then /measurements/hourly, for today's local hours."""
    start_local = local_midnight_as_iso(today_date)
    end_local = datetime.now(PKT).isoformat(timespec="seconds")

    params = {
        "datetime_from": start_local,
        "datetime_to": end_local,
        "limit": 100,
        "page": 1,
    }

    endpoints = [
        f"{OPENAQ_URL}/sensors/{sensor_id}/hours",
        f"{OPENAQ_URL}/sensors/{sensor_id}/measurements/hourly",
    ]
    problems = []

    for endpoint_index, endpoint_url in enumerate(endpoints):
        endpoint_name = "/hours" if endpoint_index == 0 else "/measurements/hourly"
        try:
            response = http_get(
                endpoint_url,
                headers=headers,
                params=params,
            )
        except Exception as exc:
            problems.append(
                f"{endpoint_name}: {type(exc).__name__}: {exc}"
            )
            continue

        if response.status_code != 200:
            problems.append(
                f"{endpoint_name}: HTTP {response.status_code}"
            )
            continue

        try:
            payload = response.json()
        except ValueError:
            problems.append(f"{endpoint_name}: response was not valid JSON")
            continue

        hourly_frame = parse_openaq_rows(payload.get("results", []))
        today_ts = pd.Timestamp(today_date)
        hourly_frame = hourly_frame[
            (hourly_frame["date"] == today_ts)
            & hourly_frame["pm25"].notna()
        ].copy()

        if hourly_frame.empty:
            problems.append(f"{endpoint_name}: no valid readings for today")
            continue

        # OpenAQ /hours should provide hourly periods. Group by hour in case
        # duplicate period rows are returned; count unique hours, not raw rows.
        hourly_frame["hour_key"] = hourly_frame["datetime"].dt.floor("h")
        hourly = (
            hourly_frame.groupby("hour_key", as_index=False)
            .agg(pm25=("pm25", "mean"))
            .sort_values("hour_key")
        )

        number_of_hours = int(hourly["hour_key"].nunique())
        coverage_pct = round(number_of_hours / 24.0 * 100.0, 1)

        if number_of_hours < MIN_HOURLY_READINGS:
            problems.append(
                f"{endpoint_name}: {number_of_hours}/24 distinct hourly readings "
                f"({coverage_pct}%; minimum is {MIN_HOURLY_READINGS})."
            )
            continue

        today_row = pd.DataFrame(
            [
                {
                    "date": today_ts,
                    "pm25": float(hourly["pm25"].mean()),
                    "coverage_pct": coverage_pct,
                    "is_partial": number_of_hours < 24,
                }
            ]
        )

        note = (
            f"Today's PM2.5 running mean uses {number_of_hours}/24 distinct "
            f"hourly readings ({coverage_pct}% coverage) from {endpoint_name}."
        )
        return today_row, note

    return pd.DataFrame(), " | ".join(problems)


def fetch_openaq_recent(
    sensor_id: int,
    today_date: date,
    days_back: int = 14,
) -> tuple[pd.DataFrame, str | None]:
    """Fetch recent daily data and today's PM2.5 only with sufficient coverage."""
    api_key = os.getenv("OPENAQ_API_KEY")
    if not api_key:
        sys.exit("Error: OPENAQ_API_KEY not found in .env")

    headers = {"X-API-Key": api_key}
    start_date = today_date - timedelta(days=days_back + 1)
    end_date = today_date + timedelta(days=1)

    # Use timezone-aware Lahore boundaries for the daily query.
    daily_params = {
        "datetime_from": local_midnight_as_iso(start_date),
        "datetime_to": local_midnight_as_iso(end_date),
        "limit": 1000,
        "page": 1,
    }

    daily_response = http_get(
        f"{OPENAQ_URL}/sensors/{sensor_id}/days",
        headers=headers,
        params=daily_params,
    )

    if daily_response.status_code != 200:
        sys.exit(
            f"OpenAQ /days error {daily_response.status_code}: "
            f"{daily_response.text[:250]}"
        )

    daily_frame = parse_openaq_rows(
        daily_response.json().get("results", [])
    )
    daily_frame = daily_frame[
        daily_frame["date"] <= pd.Timestamp(today_date)
    ]
    daily_frame = (
        daily_frame.dropna(subset=["pm25"])
        .drop_duplicates("date", keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )

    daily_frame["is_partial"] = (
        daily_frame["coverage_pct"].isna()
        | (daily_frame["coverage_pct"] < 99.9)
    )

    today_ts = pd.Timestamp(today_date)
    today_daily = daily_frame[daily_frame["date"] == today_ts]

    # Accept today's OpenAQ daily value only if its reported coverage is >=75%.
    if not today_daily.empty:
        daily_coverage = today_daily.iloc[-1]["coverage_pct"]
        if (
            pd.notna(daily_coverage)
            and float(daily_coverage) >= MIN_COVERAGE_PCT
        ):
            today_value = today_daily.iloc[-1].copy()
            today_value["is_partial"] = float(daily_coverage) < 99.9
            note = (
                f"Today's OpenAQ daily average has "
                f"{float(daily_coverage):.1f}% reported coverage."
            )
            result = pd.concat(
                [daily_frame[daily_frame["date"] != today_ts],
                 pd.DataFrame([today_value])],
                ignore_index=True,
            ).sort_values("date").reset_index(drop=True)
            return result[["date", "pm25", "coverage_pct", "is_partial"]], note

    # If today's daily average is absent or below the threshold, request hours.
    hourly_today, hourly_note = fetch_hourly_today(
        sensor_id=sensor_id,
        today_date=today_date,
        headers=headers,
    )

    if not hourly_today.empty:
        result = pd.concat(
            [daily_frame[daily_frame["date"] != today_ts], hourly_today],
            ignore_index=True,
        ).sort_values("date").reset_index(drop=True)
        return (
            result[["date", "pm25", "coverage_pct", "is_partial"]],
            hourly_note,
        )

    # Keep historical rows for display/debugging, but main() will refuse to
    # predict unless a valid row for TODAY is present.
    return (
        daily_frame[["date", "pm25", "coverage_pct", "is_partial"]].reset_index(drop=True),
        f"Today's data did not meet the minimum coverage requirement. {hourly_note or ''}".strip(),
    )


# -----------------------------------------------------------------------------
# Weather and NASA FIRMS data
# -----------------------------------------------------------------------------
def fetch_weather_recent(days_back: int = 14) -> pd.DataFrame:
    """Fetch recent hourly weather and aggregate it into daily features."""
    response = http_get(
        WEATHER_URL,
        params={
            "latitude": LAHORE_LAT,
            "longitude": LAHORE_LON,
            "hourly": ",".join(WEATHER_VARS),
            "past_days": days_back,
            "forecast_days": 1,
            "timezone": "Asia/Karachi",
        },
    )

    if response.status_code != 200:
        sys.exit(
            f"Open-Meteo error {response.status_code}: {response.text[:250]}"
        )

    payload = response.json()
    if "hourly" not in payload or not payload["hourly"].get("time"):
        sys.exit("Open-Meteo returned no hourly weather data.")

    hourly = pd.DataFrame(payload["hourly"])
    hourly["date"] = pd.to_datetime(hourly["time"]).dt.normalize()

    wind_direction_rad = np.radians(hourly["wind_direction_10m"])
    hourly["wd_sin"] = np.sin(wind_direction_rad)
    hourly["wd_cos"] = np.cos(wind_direction_rad)

    daily = hourly.groupby("date", as_index=False).agg(
        temp_mean=("temperature_2m", "mean"),
        temp_min=("temperature_2m", "min"),
        temp_max=("temperature_2m", "max"),
        humidity_mean=("relative_humidity_2m", "mean"),
        dew_point_mean=("dew_point_2m", "mean"),
        precip_sum=("precipitation", lambda values: values.sum(min_count=1)),
        pressure_mean=("surface_pressure", "mean"),
        cloud_mean=("cloud_cover", "mean"),
        wind_speed_mean=("wind_speed_10m", "mean"),
        wind_speed_max=("wind_speed_10m", "max"),
        wind_dir_sin=("wd_sin", "mean"),
        wind_dir_cos=("wd_cos", "mean"),
    )

    daily["wind_dir_deg"] = (
        np.degrees(
            np.arctan2(daily["wind_dir_sin"], daily["wind_dir_cos"])
        )
        + 360.0
    ) % 360.0

    return daily.sort_values("date").reset_index(drop=True)


def fetch_fires_recent(
    end_date: date,
    days_back: int = 10,
) -> tuple[pd.DataFrame, bool]:
    """Fetch recent NASA FIRMS VIIRS_NOAA20_NRT hotspots in five-day chunks."""
    api_key = os.getenv("FIRMS_MAP_KEY")
    empty_columns = [
        "date", "fires_100km", "fires_200km", "fires_300km", "frp_sum"
    ]

    if not api_key:
        print(
            "[WARNING] FIRMS_MAP_KEY not found in .env. "
            "Fire features will be filled with zero; this is not confirmation "
            "that there were no fires."
        )
        return pd.DataFrame(columns=empty_columns), False

    start_date = end_date - timedelta(days=days_back - 1)
    frames = []
    current_date = start_date

    while current_date <= end_date:
        chunk_days = min(5, (end_date - current_date).days + 1)
        url = (
            f"{FIRMS_URL}/{api_key}/{FIRMS_SOURCE}/"
            f"{FIRMS_AREA}/{chunk_days}/{current_date.isoformat()}"
        )

        try:
            response = http_get(url)
        except Exception as exc:
            print(f"[WARNING] NASA FIRMS request failed: {exc}")
            return pd.DataFrame(columns=empty_columns), False

        text_body = response.text.strip()
        first_line = text_body.split("\n")[0] if text_body else ""

        if (
            response.status_code != 200
            or "latitude" not in first_line.lower()
        ):
            print(
                f"[WARNING] NASA FIRMS HTTP {response.status_code}: "
                f"{text_body[:160]}"
            )
            return pd.DataFrame(columns=empty_columns), False

        chunk_frame = pd.read_csv(StringIO(text_body))
        if not chunk_frame.empty:
            frames.append(chunk_frame)

        current_date += timedelta(days=chunk_days)
        time.sleep(0.3)

    if not frames:
        return pd.DataFrame(columns=empty_columns), True

    fire_frame = pd.concat(frames, ignore_index=True).drop_duplicates()

    if "confidence" in fire_frame.columns:
        confidence = (
            fire_frame["confidence"].astype(str).str.strip().str.lower()
        )
        fire_frame = fire_frame.loc[
            ~confidence.isin(["l", "low"])
        ].copy()

    if fire_frame.empty:
        return pd.DataFrame(columns=empty_columns), True

    fire_frame["date"] = pd.to_datetime(
        fire_frame["acq_date"], errors="coerce"
    ).dt.normalize()
    fire_frame["frp"] = pd.to_numeric(
        fire_frame["frp"], errors="coerce"
    ).fillna(0.0)

    distances = haversine_km(
        fire_frame["latitude"].to_numpy(),
        fire_frame["longitude"].to_numpy(),
    )
    fire_frame["within_100"] = (distances <= 100.0).astype(int)
    fire_frame["within_200"] = (distances <= 200.0).astype(int)

    daily = fire_frame.groupby("date", as_index=False).agg(
        fires_300km=("frp", "size"),
        fires_100km=("within_100", "sum"),
        fires_200km=("within_200", "sum"),
        frp_sum=("frp", "sum"),
    )

    return daily, True


# -----------------------------------------------------------------------------
# Training feature conventions and live feature engineering
# -----------------------------------------------------------------------------
def infer_feature_conventions(train_df: pd.DataFrame) -> dict:
    """Detect rolling sum/mean conventions used by prepare.py."""

    def is_rolling_sum(base_column: str, rolling_column: str) -> bool:
        if base_column not in train_df.columns or rolling_column not in train_df.columns:
            return False
        base_mean = pd.to_numeric(
            train_df[base_column], errors="coerce"
        ).mean()
        rolling_mean = pd.to_numeric(
            train_df[rolling_column], errors="coerce"
        ).mean()
        if pd.notna(base_mean) and base_mean > 0 and pd.notna(rolling_mean):
            return bool(rolling_mean > 1.8 * base_mean)
        return False

    includes_today = True
    required_columns = {
        "pm25_today", "pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_mean3"
    }

    if required_columns.issubset(train_df.columns):
        mean_including_today = (
            train_df["pm25_mean3"]
            - train_df[["pm25_today", "pm25_lag1", "pm25_lag2"]].mean(axis=1)
        ).abs().dropna()
        mean_lag_only = (
            train_df["pm25_mean3"]
            - train_df[["pm25_lag1", "pm25_lag2", "pm25_lag3"]].mean(axis=1)
        ).abs().dropna()

        if not mean_including_today.empty and not mean_lag_only.empty:
            includes_today = bool(
                mean_including_today.median() <= mean_lag_only.median()
            )

    return {
        "fires_300_3d_sum": is_rolling_sum("fires_300km", "fires_300km_3d"),
        "fires_300_7d_sum": is_rolling_sum("fires_300km", "fires_300km_7d"),
        "fires_200_3d_sum": is_rolling_sum("fires_200km", "fires_200km_3d"),
        "pm25_roll_includes_today": includes_today,
    }


def build_daily_features(
    aqi_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    fires_df: pd.DataFrame,
    conventions: dict,
    base_date: date,
) -> pd.DataFrame:
    """Merge data on a daily calendar and recreate the training feature columns."""
    if aqi_df.empty or weather_df.empty:
        return pd.DataFrame()

    end_timestamp = pd.Timestamp(base_date)
    start_timestamp = min(
        pd.to_datetime(weather_df["date"]).min(),
        pd.to_datetime(aqi_df["date"]).min(),
    )

    calendar = pd.DataFrame(
        {"date": pd.date_range(start_timestamp, end_timestamp, freq="D")}
    )

    aqi_columns = [
        column
        for column in ["date", "pm25", "coverage_pct", "is_partial"]
        if column in aqi_df.columns
    ]
    merged = calendar.merge(
        aqi_df[aqi_columns], on="date", how="left"
    )
    merged = merged.merge(weather_df, on="date", how="left")

    if fires_df.empty:
        fires_df = pd.DataFrame(
            columns=[
                "date", "fires_100km", "fires_200km",
                "fires_300km", "frp_sum"
            ]
        )
    merged = merged.merge(fires_df, on="date", how="left")

    for column in ("fires_100km", "fires_200km", "fires_300km", "frp_sum"):
        if column not in merged.columns:
            merged[column] = 0.0
        merged[column] = pd.to_numeric(
            merged[column], errors="coerce"
        ).fillna(0.0)

    # Match prepare.py: interpolate only short internal PM2.5 gaps (max 2 days).
    merged["pm25_today"] = pd.to_numeric(
        merged["pm25"], errors="coerce"
    ).interpolate(method="linear", limit=2, limit_area="inside")

    merged["pm25_lag1"] = merged["pm25_today"].shift(1)
    merged["pm25_lag2"] = merged["pm25_today"].shift(2)
    merged["pm25_lag3"] = merged["pm25_today"].shift(3)

    if conventions.get("pm25_roll_includes_today", True):
        pm_source = merged["pm25_today"]
    else:
        pm_source = merged["pm25_today"].shift(1)

    merged["pm25_mean3"] = pm_source.rolling(3, min_periods=2).mean()
    merged["pm25_mean7"] = pm_source.rolling(7, min_periods=4).mean()

    if "pressure_mean" in merged.columns:
        merged["pressure_change"] = merged["pressure_mean"].diff(1)
    if "temp_mean" in merged.columns:
        merged["temp_change"] = merged["temp_mean"].diff(1)

    rolling_3 = merged["fires_300km"].rolling(3, min_periods=1)
    rolling_7 = merged["fires_300km"].rolling(7, min_periods=1)
    rolling_200_3 = merged["fires_200km"].rolling(3, min_periods=1)

    merged["fires_300km_3d"] = (
        rolling_3.sum()
        if conventions["fires_300_3d_sum"]
        else rolling_3.mean()
    )
    merged["fires_300km_7d"] = (
        rolling_7.sum()
        if conventions["fires_300_7d_sum"]
        else rolling_7.mean()
    )
    merged["fires_200km_3d"] = (
        rolling_200_3.sum()
        if conventions["fires_200_3d_sum"]
        else rolling_200_3.mean()
    )

    month_number = merged["date"].dt.month
    merged["month_sin"] = np.sin(2.0 * np.pi * month_number / 12.0)
    merged["month_cos"] = np.cos(2.0 * np.pi * month_number / 12.0)

    return merged


# -----------------------------------------------------------------------------
# Model input preparation and main program
# -----------------------------------------------------------------------------
def fill_missing_model_features(
    row: pd.Series,
    train_df: pd.DataFrame,
    feature_columns: list[str],
    base_date: date,
) -> tuple[pd.Series, list[str]]:
    """Fill missing non-PM2.5 live features using same-month historical medians."""
    missing_columns = row[row.isna()].index.tolist()
    filled_messages = []

    if "pm25_today" in missing_columns:
        raise RuntimeError("Cannot predict because today's PM2.5 input is missing.")

    if not missing_columns:
        return row, filled_messages

    month_number = base_date.month
    month_frame = train_df

    if {"month_sin", "month_cos"}.issubset(train_df.columns):
        angles = np.degrees(
            np.arctan2(train_df["month_sin"], train_df["month_cos"])
        )
        month_values = (np.rint(angles / 30.0).astype(int) % 12)
        month_values = np.where(month_values == 0, 12, month_values)
        candidate = train_df.loc[month_values == month_number]
        if not candidate.empty:
            month_frame = candidate

    for column in missing_columns:
        if column not in train_df.columns:
            raise RuntimeError(
                f"Cannot fill missing feature '{column}': it is not in training data."
            )

        fill_value = pd.to_numeric(
            month_frame[column], errors="coerce"
        ).median()

        if pd.isna(fill_value):
            fill_value = pd.to_numeric(
                train_df[column], errors="coerce"
            ).median()

        if pd.isna(fill_value):
            raise RuntimeError(
                f"Cannot safely fill missing model feature '{column}'."
            )

        row[column] = float(fill_value)
        filled_messages.append(
            f"{column} = {float(fill_value):.2f} (historical month-{month_number} median)"
        )

    # Make sure the final row follows the exact training feature order.
    return row[feature_columns], filled_messages


def main():
    parser = argparse.ArgumentParser(
        description="Live next-day Lahore PM2.5/AQI forecast"
    )
    parser.add_argument(
        "--sensor",
        type=int,
        default=DEFAULT_SENSOR_ID,
        help=f"OpenAQ PM2.5 sensor ID (default: {DEFAULT_SENSOR_ID})",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List active Lahore PM2.5 sensors",
    )
    args = parser.parse_args()

    if args.list:
        list_active_sensors()
        return

    if not os.getenv("OPENAQ_API_KEY"):
        sys.exit("Error: OPENAQ_API_KEY not found in .env")

    for required_path in (DATA_PATH, RESULTS_PATH):
        if not required_path.exists():
            sys.exit(
                f"Missing {required_path}. Run prepare.py and train.py first."
            )

    train_df = pd.read_csv(DATA_PATH)
    feature_columns = [
        column
        for column in train_df.columns
        if column not in ("date", TARGET, "split")
    ]

    results = pd.read_csv(RESULTS_PATH, index_col="model")
    model_names = [
        name
        for name in results.index
        if name != BASELINE_NAME
        and (MODELS_DIR / f"{name}.joblib").exists()
    ]

    if not model_names:
        sys.exit(f"No trained model files found in {MODELS_DIR}.")

    if "rmse_val" in results.columns:
        validation_scores = pd.to_numeric(
            results.loc[model_names, "rmse_val"], errors="coerce"
        )
        if validation_scores.notna().any():
            best_model_name = validation_scores.idxmin()
        else:
            best_model_name = model_names[0]
    else:
        best_model_name = model_names[0]

    conventions = infer_feature_conventions(train_df)

    now_pkt = datetime.now(PKT)
    today_date = now_pkt.date()

    print("=" * 72)
    print("SmogSense — Lahore Live PM2.5 / AQI Forecast")
    print("=" * 72)
    print(f"Current PKT time : {now_pkt.strftime('%Y-%m-%d %H:%M')}")
    print(f"Sensor ID        : {args.sensor}")
    print(f"Required coverage: at least {MIN_HOURLY_READINGS}/24 hours ({MIN_COVERAGE_PCT:.0f}%)")

    print("\nFetching recent OpenAQ PM2.5 data...")
    aqi_frame, hours_note = fetch_openaq_recent(
        args.sensor,
        today_date,
        days_back=14,
    )

    if hours_note:
        print(f"  OpenAQ note: {hours_note}")

    if aqi_frame.empty:
        sys.exit(
            f"No valid recent PM2.5 readings returned for sensor {args.sensor}. "
            "Run with --list to check active sensors."
        )

    # CRITICAL: use today's row only. Do not silently fall back to yesterday.
    today_rows = aqi_frame[
        aqi_frame["date"] == pd.Timestamp(today_date)
    ]

    if today_rows.empty:
        sys.exit(
            f"\nCannot generate tomorrow's forecast. OpenAQ did not provide "
            f"a valid PM2.5 reading for today ({today_date}) with at least "
            f"{MIN_HOURLY_READINGS}/24 hourly readings.\n"
            f"Latest available date: {aqi_frame['date'].max().date()}.\n"
            "The script has stopped instead of using yesterday's value. "
            "Try again later or use another verified data source."
        )

    latest_row = today_rows.iloc[-1]
    coverage_value = latest_row["coverage_pct"]

    if pd.isna(coverage_value) or float(coverage_value) < MIN_COVERAGE_PCT:
        sys.exit(
            f"Today's PM2.5 coverage is insufficient: {coverage_value}. "
            f"At least {MIN_COVERAGE_PCT:.0f}% is required."
        )

    base_date = latest_row["date"].date()
    forecast_date = base_date + timedelta(days=1)
    age_days = (today_date - base_date).days
    coverage_text = f"{float(coverage_value):.1f}%"
    current_pm25 = float(latest_row["pm25"])
    is_partial = bool(latest_row["is_partial"])

    print("\nAccepted PM2.5 input:")
    print(f"  Base date        : {base_date}")
    print(f"  PM2.5            : {current_pm25:.2f} µg/m³")
    print(f"  Coverage         : {coverage_text}")
    print(f"  Reading status   : {'PRELIMINARY' if is_partial else 'COMPLETE'}")
    print(f"  Forecast target  : {forecast_date}")

    if base_date != today_date or age_days != 0:
        sys.exit(
            "Safety stop: the accepted PM2.5 input is not from today's local date."
        )

    print("\nFetching Open-Meteo recent weather...")
    weather_frame = fetch_weather_recent(days_back=14)

    print("Fetching NASA FIRMS near-real-time fire hotspots...")
    fires_frame, fires_ok = fetch_fires_recent(
        base_date,
        days_back=10,
    )
    print(
        f"  FIRMS status: {'OK' if fires_ok else 'FALLBACK / NOT AVAILABLE'} "
        f"| dates with hotspots: {len(fires_frame)}"
    )

    merged = build_daily_features(
        aqi_frame,
        weather_frame,
        fires_frame,
        conventions,
        base_date,
    )

    if merged.empty:
        sys.exit("No merged daily input rows were produced.")

    # Show recent inputs for transparency.
    display_columns = [
        "date", "pm25", "temp_mean", "humidity_mean", "precip_sum",
        "wind_speed_mean", "wind_dir_deg", "fires_200km", "fires_300km",
    ]
    available_display_columns = [
        column for column in display_columns if column in merged.columns
    ]
    recent = merged[available_display_columns].tail(7).copy()

    if "date" in recent.columns:
        recent["date"] = pd.to_datetime(recent["date"]).dt.strftime("%Y-%m-%d")
    if "wind_dir_deg" in recent.columns:
        recent["wind_dir"] = recent["wind_dir_deg"].map(deg_to_compass)
        recent = recent.drop(columns=["wind_dir_deg"])

    print("\nRecent fetched inputs:")
    print(recent.round(2).to_string(index=False))

    # The final merged row must correspond to today's base date.
    live_base_rows = merged[
        pd.to_datetime(merged["date"]).dt.date == base_date
    ]
    if live_base_rows.empty:
        sys.exit(f"Could not construct model features for base date {base_date}.")

    live_row = live_base_rows.iloc[-1][feature_columns].astype(float)

    if pd.isna(live_row.get("pm25_today", np.nan)):
        sys.exit("Cannot predict: model feature pm25_today is missing.")

    live_row, filled_messages = fill_missing_model_features(
        live_row,
        train_df,
        feature_columns,
        base_date,
    )

    if filled_messages:
        print("\nMissing non-PM2.5 features filled from historical medians:")
        for message in filled_messages:
            print(f"  - {message}")

    model_input = pd.DataFrame(
        [[float(live_row[column]) for column in feature_columns]],
        columns=feature_columns,
    )

    print(f"\n{'=' * 72}")
    print(f"FORECAST FOR {forecast_date} (base date {base_date})")
    print(f"{'=' * 72}")

    baseline_aqi = int(pm25_to_aqi(current_pm25))
    print(
        f"  Persistence baseline: {current_pm25:7.1f} µg/m³ | "
        f"US AQI {baseline_aqi:3d} | {aqi_category(baseline_aqi)}"
    )

    log_rows = []
    for model_name in model_names:
        model_path = MODELS_DIR / f"{model_name}.joblib"
        model = joblib.load(model_path)

        predicted_pm25 = max(0.0, float(model.predict(model_input)[0]))
        predicted_aqi = int(pm25_to_aqi(predicted_pm25))
        predicted_category = aqi_category(predicted_aqi)

        test_rmse = np.nan
        winter_rmse = np.nan
        if model_name in results.index:
            if "rmse_test" in results.columns:
                value = pd.to_numeric(
                    pd.Series([results.loc[model_name, "rmse_test"]]),
                    errors="coerce",
                ).iloc[0]
                if pd.notna(value):
                    test_rmse = float(value)
            if "rmse_test_winter" in results.columns:
                value = pd.to_numeric(
                    pd.Series([results.loc[model_name, "rmse_test_winter"]]),
                    errors="coerce",
                ).iloc[0]
                if pd.notna(value):
                    winter_rmse = float(value)

        best_marker = "  <-- best by validation RMSE" if model_name == best_model_name else ""
        rmse_text = (
            f"historical test RMSE={test_rmse:.1f}"
            if pd.notna(test_rmse)
            else "historical test RMSE=n/a"
        )
        winter_text = (
            f"winter RMSE={winter_rmse:.1f}"
            if pd.notna(winter_rmse)
            else "winter RMSE=n/a"
        )

        print(
            f"  {model_name:<14}: {predicted_pm25:7.1f} µg/m³ | "
            f"US AQI {predicted_aqi:3d} | {predicted_category:<24} | "
            f"{rmse_text} | {winter_text}{best_marker}"
        )

        log_rows.append(
            {
                "run_pkt": now_pkt.strftime("%Y-%m-%d %H:%M"),
                "sensor_id": args.sensor,
                "base_date": base_date.isoformat(),
                "forecast_date": forecast_date.isoformat(),
                "coverage_pct": float(coverage_value),
                "is_partial": is_partial,
                "fires_api_ok": bool(fires_ok),
                "model": model_name,
                "pm25_today": round(current_pm25, 2),
                "pred_pm25": round(predicted_pm25, 2),
                "pred_aqi": predicted_aqi,
                "pred_category": predicted_category,
            }
        )

    # Save forecast history without duplicating the same sensor/date/model row.
    if log_rows:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        new_log = pd.DataFrame(log_rows)

        if LOG_PATH.exists():
            old_log = pd.read_csv(LOG_PATH)
            combined_log = pd.concat(
                [old_log, new_log], ignore_index=True
            )
            combined_log = combined_log.drop_duplicates(
                subset=["sensor_id", "base_date", "model"],
                keep="last",
            )
        else:
            combined_log = new_log

        combined_log.to_csv(LOG_PATH, index=False)
        print(f"\nForecast log saved to: {LOG_PATH}")

    print("\nImportant notes:")
    print("  - Training data source: US Diplomatic Post reference monitor (2019-2025).")
    print(f"  - Live data source: OpenAQ sensor {args.sensor}.")
    print(
        "  - Today's PM2.5 input meets the configured 18/24-hour minimum, "
        "but a partial-day average is still preliminary."
        if is_partial
        else "  - Today's PM2.5 input was reported as complete."
    )
    if not fires_ok:
        print(
            "  - FIRMS data was unavailable. Fire features may use zero fallback "
            "values; this does not prove there were no fires."
        )
    print(
        "  - Historical test RMSE values are reference metrics, not live "
        "prediction confidence intervals."
    )
    print("  - US AQI conversion follows the formula currently in prepare.py.")


if __name__ == "__main__":
    main()
