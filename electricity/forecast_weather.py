"""The weather FORECAST that was available the day before (no oracle): Open-Meteo "previous runs" archive.

`<variable>_previous_day1` = the value forecast for that hour by the model run of the day before. Hourly values are
aggregated to the same daily columns as the observed weather (max / min temperature, rain, solar radiation, cloud,
wind in Melbourne, wind at 100 m in western Victoria and South Australia). Days the archive does not cover stay empty.

    uv run python -m electricity.forecast_weather       # → data/weather_forecast.parquet + coverage printed
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from electricity.sources import DATA, PLACES

API = ("https://previous-runs-api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&hourly={vars}"
       "&start_date={a}&end_date={b}&timezone=Australia%2FMelbourne")
START, MEL_VARS = "2021-01-01", "temperature_2m,precipitation,shortwave_radiation,cloud_cover,wind_speed_10m"


def hourly(place: str, variables: str, a: str, b: str) -> pd.DataFrame:
    lat, lon = PLACES[place]
    names = ",".join(f"{v}_previous_day1" for v in variables.split(","))
    r = requests.get(API.format(lat=lat, lon=lon, vars=names, a=a, b=b), timeout=300,
                     headers={"User-Agent": "electricity-teaching-project (python requests)"})
    r.raise_for_status()
    h = r.json()["hourly"]
    time.sleep(1.0)
    return pd.DataFrame({k.replace("_previous_day1", ""): v for k, v in h.items() if k != "time"}, index=pd.to_datetime(h["time"]))


def main() -> None:
    end = pd.read_parquet(DATA / "daily.parquet").index.max().strftime("%Y-%m-%d")
    m = hourly("mel", MEL_VARS, START, end)
    g = m.groupby(m.index.normalize())
    full = lambda s: s.count() == 24  # noqa: E731  only days with all 24 forecast hours
    day = pd.DataFrame({
        "max_temperature": g.temperature_2m.max().where(g.temperature_2m.apply(full)),
        "min_temperature": g.temperature_2m.min().where(g.temperature_2m.apply(full)),
        "rainfall": g.precipitation.sum(min_count=24),
        "solar_exposure": g.shortwave_radiation.sum(min_count=24) * 0.0036,  # W/m² hourly → MJ/m² per day
        "cloud_cover": g.cloud_cover.mean().where(g.cloud_cover.apply(full)),
        "wind_mel": g.wind_speed_10m.mean().where(g.wind_speed_10m.apply(full)),
    })
    for place in ("wvic", "sa"):
        w = hourly(place, "wind_speed_100m", START, end)
        gw = w.groupby(w.index.normalize()).wind_speed_100m
        day[f"wind_{place}"] = gw.mean().where(gw.apply(full))
    day.index.name = "date"
    day.to_parquet(DATA / "weather_forecast.parquet")
    ok = day.notna().all(axis=1)
    print(f"{len(day)} days, complete forecast on {int(ok.sum())} ({ok.mean():.0%})")
    print(ok.groupby(day.index.year).mean().round(2).to_string())


if __name__ == "__main__":
    main()
