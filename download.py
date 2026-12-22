"""Download the three data sources into data/raw/.
Sources
  Air quality : OpenAQ, US Diplomatic Post Lahore (sensor 25135), daily PM2.5   -> data/raw/aqi_daily.csv
  Weather     : Open-Meteo historical weather API (no key needed), hourly       -> data/raw/weather_hourly.csv
  Fires       : NASA FIRMS, VIIRS NOAA-20 hotspots in a box of about 300 km
                around Lahore (5 days per request, so it takes 10 to 20 minutes) -> data/raw/fires.csv
"""
import os
import shutil
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
RAW = Path("data/raw")
START, END = date(2019, 5, 1), date(2025, 3, 31)

LAT, LON = 31.5497, 74.3436  # Lahore
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "precipitation",
                "surface_pressure", "cloud_cover", "wind_speed_10m", "wind_direction_10m"]

OPENAQ_URL = "https://api.openaq.org/v3"
SENSOR_ID = 25135  # US Diplomatic Post: Lahore (PM2.5)

FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
FIRMS_AREA = "71.2,28.85,77.5,34.25"  # west,south,east,north (about 300 km around Lahore)
FIRMS_SOURCE = "VIIRS_NOAA20_SP"
FIRE_COLUMNS = ["latitude", "longitude", "acq_date", "acq_time", "confidence", "frp"]


def get(url, **kwargs):
    """GET with retries. Returns the response (the caller checks the status code)."""
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=90, **kwargs)
        except requests.RequestException as e:
            print(f"  network problem ({type(e).__name__}), retrying ...")
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            print(f"  server said {r.status_code}, waiting ...")
            time.sleep(15 * (attempt + 1))
            continue
        return r
    sys.exit("Could not reach the server after several tries. Check your internet and run again.")


def download_weather():
    out = RAW / "weather_hourly.csv"
    if out.exists():
        print(f"[weather] {out} already exists, skipping.")
        return
    frames = []
    for year in range(START.year, END.year + 1):
        s, e = max(START, date(year, 1, 1)), min(END, date(year, 12, 31))
        print(f"[weather] {s} to {e}")
        r = get(WEATHER_URL, params={"latitude": LAT, "longitude": LON, "start_date": s.isoformat(),
                                     "end_date": e.isoformat(), "hourly": ",".join(WEATHER_VARS),
                                     "timezone": "Asia/Karachi"})
        if r.status_code != 200:
            sys.exit(f"Open-Meteo error {r.status_code}: {r.text[:200]}")
        frames.append(pd.DataFrame(r.json()["hourly"]))
        time.sleep(1)
    df = pd.concat(frames, ignore_index=True).rename(columns={"time": "datetime"})
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.drop_duplicates("datetime").sort_values("datetime")
    df.to_csv(out, index=False)
    print(f"[weather] saved {len(df)} hourly rows to {out}")


def download_aqi():
    out = RAW / "aqi_daily.csv"
    if out.exists():
        print(f"[aqi] {out} already exists, skipping.")
        return
    key = os.getenv("OPENAQ_API_KEY")
    if not key:
        sys.exit("OPENAQ_API_KEY not found in .env")
    rows, page = [], 1
    while True:
        r = get(f"{OPENAQ_URL}/sensors/{SENSOR_ID}/days", headers={"X-API-Key": key},
                params={"datetime_from": f"{START}T00:00:00Z", "datetime_to": f"{END}T23:59:59Z",
                        "limit": 1000, "page": page})
        if r.status_code != 200:
            sys.exit(f"OpenAQ error {r.status_code}: {r.text[:200]}")
        results = r.json().get("results", [])
        for item in results:
            period = item.get("period") or {}
            rows.append({"datetime": (period.get("datetimeFrom") or {}).get("local"),
                         "pm25": item.get("value"),
                         "coverage_pct": (item.get("coverage") or {}).get("percentComplete")})
        print(f"[aqi] page {page}: {len(results)} rows")
        if len(results) < 1000:
            break
        page += 1
        time.sleep(1)
    if not rows:
        sys.exit("OpenAQ returned no data for this sensor.")
    df = pd.DataFrame(rows)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert("Asia/Karachi").dt.tz_localize(None)
    df = df.drop_duplicates("datetime").sort_values("datetime")
    df.to_csv(out, index=False)
    print(f"[aqi] saved {len(df)} days to {out} ({df['datetime'].min().date()} to {df['datetime'].max().date()}), "
          f"missing PM2.5: {df['pm25'].isna().sum()}")


def download_fires():
    out = RAW / "fires.csv"
    if out.exists():
        print(f"[fires] {out} already exists, skipping.")
        return
    key = os.getenv("FIRMS_MAP_KEY")
    if not key:
        sys.exit("FIRMS_MAP_KEY not found in .env")
    tmp = RAW / "_fires_tmp"  # small pieces, so an interrupted run can continue; deleted at the end
    tmp.mkdir(parents=True, exist_ok=True)
    total = (END - START).days // 5 + 1
    cur, i = START, 0
    while cur <= END:
        n = min(5, (END - cur).days + 1)
        piece = tmp / f"{cur.isoformat()}.csv"
        if not piece.exists():
            r = get(f"{FIRMS_URL}/{key}/{FIRMS_SOURCE}/{FIRMS_AREA}/{n}/{cur.isoformat()}")
            first_line = r.text.strip().split("\n")[0] if r.text.strip() else ""
            if r.status_code != 200 or "latitude" not in first_line:
                sys.exit(f"FIRMS said (HTTP {r.status_code}): {r.text[:200]}\n"
                         "Stopping. Run the script again to continue from here.")
            piece.write_text(r.text)
            time.sleep(0.3)
        i += 1
        if i % 40 == 0 or cur + timedelta(days=n) > END:
            print(f"[fires] {i}/{total} pieces done (up to {cur})")
        cur += timedelta(days=n)
    frames = [pd.read_csv(p) for p in sorted(tmp.glob("*.csv"))]
    frames = [f[FIRE_COLUMNS] for f in frames if len(f)]
    df = pd.concat(frames, ignore_index=True).drop_duplicates()
    df.to_csv(out, index=False)
    shutil.rmtree(tmp)
    print(f"[fires] saved {len(df)} hotspots to {out} ({df['acq_date'].min()} to {df['acq_date'].max()})")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    download_aqi()
    download_weather()
    download_fires()
    print("\nDone. Files in data/raw/:")
    for p in sorted(RAW.iterdir()):
        print(f"  {p.name}  ({p.stat().st_size / 1e6:.1f} MB)")