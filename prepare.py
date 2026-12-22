"""Merge the three sources into one daily table, clean it, and build the model table.

Reads : data/raw/aqi_daily.csv, data/raw/weather_hourly.csv, data/raw/fires.csv
Writes: data/daily_merged.csv   clean daily table (PM2.5 gaps are kept, used for the graphs)
        data/model_table.csv    features + target (tomorrow's PM2.5) + train/val/test label

AQI conversion uses the U.S. EPA's revised 2024 PM2.5 breakpoints.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW, DATA = Path("data/raw"), Path("data")
LAHORE = (31.5497, 74.3436)
TRAIN_END, VAL_END = "2023-04-30", "2024-04-30"

# U.S. EPA revised 2024 PM2.5 AQI breakpoints.
# Concentrations are truncated to 0.1 µg/m³ before AQI calculation.
# For PM2.5 concentrations above 325.4 µg/m³, the Hazardous segment is
# extrapolated as specified by EPA; the resulting AQI can exceed 500.
BREAKS = [
    (0.0, 9.0, 0, 50),
    (9.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200),
    (125.5, 225.4, 201, 300),
    (225.5, 325.4, 301, 500),
]


def pm25_to_aqi(pm):
    """Convert a 24-hour PM2.5 concentration (µg/m³) to U.S. EPA AQI."""
    if pd.isna(pm):
        return np.nan

    pm = float(pm)
    if not np.isfinite(pm):
        return np.nan

    # EPA truncates PM2.5 concentration to one decimal place.
    pm = np.floor(pm * 10.0) / 10.0
    pm = max(pm, 0.0)

    for lo, hi, a_lo, a_hi in BREAKS:
        if pm <= hi:
            aqi_value = ((a_hi - a_lo) / (hi - lo)) * (pm - lo) + a_lo
            return int(np.floor(aqi_value + 0.5))

    # Above 325.4 µg/m³, extend the Hazardous breakpoint segment.
    lo, hi, a_lo, a_hi = BREAKS[-1]
    aqi_value = ((a_hi - a_lo) / (hi - lo)) * (pm - lo) + a_lo
    return int(np.floor(aqi_value + 0.5))


def aqi_category(aqi):
    """Return the U.S. EPA AQI health category."""
    if pd.isna(aqi):
        return np.nan
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Moderate"
    if aqi <= 150:
        return "Unhealthy for Sensitive Groups"
    if aqi <= 200:
        return "Unhealthy"
    if aqi <= 300:
        return "Very Unhealthy"
    return "Hazardous"


def load_aqi():
    d = pd.read_csv(RAW / "aqi_daily.csv", parse_dates=["datetime"])
    d["date"] = d["datetime"].dt.normalize()
    d = d.groupby("date", as_index=False).agg(pm25=("pm25", "mean"))
    bad = (d["pm25"] < 0) | (d["pm25"] > 1000)
    print(f"AQI: {len(d)} days, {int(bad.sum())} impossible values removed")
    d.loc[bad, "pm25"] = np.nan
    return d


def load_weather():
    w = pd.read_csv(RAW / "weather_hourly.csv", parse_dates=["datetime"])
    w["date"] = w["datetime"].dt.normalize()
    rad = np.deg2rad(w["wind_direction_10m"])
    w["dir_sin"], w["dir_cos"] = np.sin(rad), np.cos(rad)
    return w.groupby("date").agg(
        temp_mean=("temperature_2m", "mean"), temp_min=("temperature_2m", "min"),
        temp_max=("temperature_2m", "max"), humidity_mean=("relative_humidity_2m", "mean"),
        dew_point_mean=("dew_point_2m", "mean"), precip_sum=("precipitation", "sum"),
        pressure_mean=("surface_pressure", "mean"), cloud_mean=("cloud_cover", "mean"),
        wind_speed_mean=("wind_speed_10m", "mean"), wind_speed_max=("wind_speed_10m", "max"),
        wind_dir_sin=("dir_sin", "mean"), wind_dir_cos=("dir_cos", "mean")).reset_index()


def haversine_km(lat, lon):
    la0, lo0 = np.deg2rad(LAHORE[0]), np.deg2rad(LAHORE[1])
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    a = np.sin((la - la0) / 2) ** 2 + np.cos(la0) * np.cos(la) * np.sin((lo - lo0) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def load_fires():
    f = pd.read_csv(RAW / "fires.csv")
    n0 = len(f)
    f = f[f["confidence"].astype(str).str.lower().str[0] != "l"].copy()  # drop low-confidence detections
    print(f"Fires: {n0} hotspots, {n0 - len(f)} low-confidence removed")
    f["date"] = pd.to_datetime(f["acq_date"])
    dist = haversine_km(f["latitude"].values, f["longitude"].values)
    f["in100"], f["in200"] = dist <= 100, dist <= 200
    return f.groupby("date").agg(fires_300km=("frp", "size"), fires_100km=("in100", "sum"),
                                 fires_200km=("in200", "sum"), frp_sum=("frp", "sum")).reset_index()


def season(d):
    y = d.year if d.month >= 10 else d.year - 1
    return f"{y}-{str(y + 1)[2:]}"


def build_daily():
    aqi = load_aqi()
    df = pd.DataFrame({"date": pd.date_range(aqi["date"].min(), aqi["date"].max(), freq="D")})
    df = df.merge(aqi, on="date", how="left").merge(load_weather(), on="date", how="left")
    df = df.merge(load_fires(), on="date", how="left")
    for c in ["fires_300km", "fires_100km", "fires_200km", "frp_sum"]:
        df[c] = df[c].fillna(0)
    df["aqi"] = df["pm25"].apply(pm25_to_aqi)
    df["aqi_category"] = df["aqi"].apply(aqi_category)
    return df


def build_model_table(df):
    df = df.sort_values("date").reset_index(drop=True)
    # Kept unchanged from the supplied version so the PM2.5 feature rows and
    # trained-regression dataset are not silently altered by this AQI-only update.
    pm = df["pm25"].interpolate(limit=2, limit_area="inside")  # feature values only
    X = pd.DataFrame({"date": df["date"]})
    X["pm25_today"] = pm
    for k in (1, 2, 3):
        X[f"pm25_lag{k}"] = pm.shift(k)
    X["pm25_mean3"] = pm.rolling(3, min_periods=2).mean()
    X["pm25_mean7"] = pm.rolling(7, min_periods=4).mean()
    for c in ["temp_mean", "temp_min", "temp_max", "humidity_mean", "dew_point_mean", "precip_sum",
              "pressure_mean", "cloud_mean", "wind_speed_mean", "wind_speed_max", "wind_dir_sin", "wind_dir_cos"]:
        X[c] = df[c]
    X["pressure_change"] = df["pressure_mean"].diff()
    X["temp_change"] = df["temp_mean"].diff()
    for c in ["fires_300km", "fires_100km", "fires_200km", "frp_sum"]:
        X[c] = df[c]
    X["fires_300km_3d"] = df["fires_300km"].rolling(3, min_periods=1).mean()
    X["fires_300km_7d"] = df["fires_300km"].rolling(7, min_periods=1).mean()
    X["fires_200km_3d"] = df["fires_200km"].rolling(3, min_periods=1).mean()
    month = df["date"].dt.month
    X["month_sin"], X["month_cos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
    X["target_pm25_tomorrow"] = df["pm25"].shift(-1)  # real value, never filled in
    X = X.dropna().reset_index(drop=True)
    X["split"] = np.where(X["date"] <= TRAIN_END, "train", np.where(X["date"] <= VAL_END, "val", "test"))
    return X


def main():
    df = build_daily()
    DATA.mkdir(exist_ok=True)
    df.to_csv(DATA / "daily_merged.csv", index=False)
    print(f"\nSaved data/daily_merged.csv: {len(df)} days ({df['date'].min().date()} to {df['date'].max().date()})")
    print(f"PM2.5 missing: {df['pm25'].isna().sum()} days ({100 * df['pm25'].isna().mean():.1f}%)")
    print(f"Weather missing: {df['temp_mean'].isna().sum()} days")

    w = df[df["date"].dt.month.isin([10, 11, 12, 1, 2])].copy()
    w["season"] = w["date"].apply(season)
    rep = w.groupby("season").agg(days=("date", "size"), pm25_missing=("pm25", lambda s: s.isna().sum()),
                                  pm25_mean=("pm25", "mean"), pm25_max=("pm25", "max"))
    rep["missing_%"] = (100 * rep["pm25_missing"] / rep["days"]).round(1)
    print("\nWinter (Oct-Feb) coverage:")
    print(rep.round(1).to_string())

    mt = build_model_table(df)
    mt.to_csv(DATA / "model_table.csv", index=False)
    print(f"\nSaved data/model_table.csv: {len(mt)} rows, {mt.shape[1] - 3} features")
    print(mt["split"].value_counts().reindex(["train", "val", "test"]).to_string())


if __name__ == "__main__":
    main()
