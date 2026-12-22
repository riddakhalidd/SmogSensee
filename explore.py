"""Five graphs that show the data (for the report: dataset visualization).
Reads : data/daily_merged.csv
Writes: outputs/1_pm25_over_time.png          trend and gaps
        outputs/2_monthly_pattern.png         seasonality of PM2.5 and fire hotspots
        outputs/3_correlation_heatmap.png     which variables move together (winter days)
        outputs/4_fires_vs_pm25.png           fire hotspots against PM2.5 (winter days)
        outputs/5_pm25_by_wind_direction.png  PM2.5 by the direction the wind comes from (winter)
"""
from pathlib import Path
import matplotlib

matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("outputs")
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25,
                    "axes.spines.top": False, "axes.spines.right": False})


def save(name):
    OUT.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUT / name)
    plt.close()
    print(f"  saved outputs/{name}")


def main():
    df = pd.read_csv("data/daily_merged.csv", parse_dates=["date"])
    df["month"] = df["date"].dt.month
    winter = df[df["month"].isin([10, 11, 12, 1, 2])].copy()
    print(f"{len(df)} days loaded, {len(winter)} of them in winter (Oct to Feb)")

    # 1. PM2.5 over time
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(df["date"], df["pm25"], color=BLUE, lw=0.8)
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_title("Daily PM2.5 in Lahore (breaks in the line = missing sensor data)")
    save("1_pm25_over_time.png")

    # 2. Monthly pattern
    m = df.groupby("month").agg(pm25=("pm25", "mean"), fires=("fires_300km", "mean"))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(m.index - 0.2, m["pm25"], width=0.4, color=BLUE)
    ax.set_ylabel("Mean PM2.5 (µg/m³)", color=BLUE)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Month")
    ax2 = ax.twinx()
    ax2.bar(m.index + 0.2, m["fires"], width=0.4, color=ORANGE)
    ax2.set_ylabel("Mean fire hotspots per day", color=ORANGE)
    ax2.grid(False)
    ax.set_title("Seasonal pattern: PM2.5 (blue) and fire hotspots (orange)")
    save("2_monthly_pattern.png")

    # 3. Correlation heatmap (winter)
    cols = ["pm25", "temp_mean", "humidity_mean", "dew_point_mean", "precip_sum", "pressure_mean",
            "cloud_mean", "wind_speed_mean", "fires_300km", "fires_200km", "frp_sum"]
    c = winter[cols].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation between variables (winter days)")
    save("3_correlation_heatmap.png")

    # 4. Fires vs PM2.5 (winter)
    w = winter.copy()
    w["fires_3d"] = df["fires_300km"].rolling(3, min_periods=1).mean().loc[w.index]
    ok = w[["fires_3d", "pm25"]].dropna()
    r = ok["fires_3d"].corr(ok["pm25"])
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.scatter(ok["fires_3d"], ok["pm25"], s=8, alpha=0.4, color=ORANGE)
    ax.set_xlabel("Fire hotspots per day (3-day average, 300 km box)")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_title(f"Fires vs PM2.5 on winter days (correlation = {r:.2f})")
    save("4_fires_vs_pm25.png")

    # 5. PM2.5 by wind direction (winter)
    angle = np.degrees(np.arctan2(winter["wind_dir_sin"], winter["wind_dir_cos"])) % 360
    sector = (((angle + 22.5) % 360) // 45).astype(int)
    names = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    by_dir = winter.groupby(sector)["pm25"].mean().reindex(range(8))
    fig = plt.figure(figsize=(5.2, 5.2))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.bar(np.radians(np.arange(8) * 45), by_dir.fillna(0).values, width=np.radians(40), color=BLUE, alpha=0.85)
    ax.set_xticks(np.radians(np.arange(8) * 45), names)
    ax.set_title("Mean PM2.5 by wind direction\n(direction the wind comes from, winter)", pad=18)
    save("5_pm25_by_wind_direction.png")

    rest = df[~df["month"].isin([10, 11, 12, 1, 2])]["pm25"].mean()
    print("\n--- Summary for the report ---")
    print(f"Mean PM2.5: winter {winter['pm25'].mean():.0f} vs rest of year {rest:.0f} µg/m³")
    print("Mean winter PM2.5 by wind direction:")
    print(by_dir.round(0).rename(dict(enumerate(names))).to_string())
    print(f"Winter correlation, PM2.5 vs 3-day average fires: {r:.2f}")
    cat = df["aqi_category"].value_counts()
    print("Days per AQI category:")
    print(cat.to_string())


if __name__ == "__main__":
    main()