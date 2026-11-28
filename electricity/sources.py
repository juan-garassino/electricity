"""New data: daily Victorian price and demand rebuilt from AEMO, with context series, 2015-01-01 → last full month.

  AEMO "aggregated price and demand" CSVs (public, one per region per month, 30-min until Sep 2021, 5-min after):
      VIC1 price + demand (the target region) and NSW1, SA1, QLD1, TAS1 prices (interconnected neighbours)
  Open-Meteo archive (public, no key): Melbourne daily max / min temperature, rain, solar radiation, cloud cover, wind;
      mean wind at 100 m in western Victoria and mid-north South Australia (where the wind farms are)
  Public holidays: the `holidays` package (Victoria)

Daily values: RRP = mean of the day's intervals, demand = energy in MWh (mean MW x 24). Interval timestamps are the
END of the interval (AEMO convention), so each one is shifted back by one interval before taking the date. The build is
checked against the Kaggle file (raw_data/complete_dataset.csv) on the days both have.
Downloads are cached in data/aemo/ (skipped when present), one request per second.

    uv run python -m electricity.sources            # → data/daily.parquet + data/daily_check.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
AEMO = "https://www.aemo.com.au/aemo/data/nem/priceanddemand/PRICE_AND_DEMAND_{ym}_{region}.csv"
REGIONS = ["VIC1", "NSW1", "SA1", "QLD1", "TAS1"]
METEO = ("https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={a}&end_date={b}"
         "&daily={vars}&timezone=Australia%2FMelbourne")
# where the weather matters: Melbourne (demand), western Victoria and mid-north South Australia (wind farms)
PLACES = {"mel": (-37.81, 144.96), "wvic": (-37.40, 142.60), "sa": (-33.50, 138.60)}
START = pd.Timestamp("2015-01-01")
session = requests.Session()
session.headers["User-Agent"] = "electricity-teaching-project (python requests)"


def month_file(region: str, ym: str) -> Path:
    path = DATA / "aemo" / f"{region}_{ym}.csv"
    if not path.exists():
        r = session.get(AEMO.format(ym=ym, region=region), timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
        time.sleep(1.0)
    return path


def region_daily(region: str, months: list[str]) -> pd.DataFrame:
    parts = []
    for ym in months:
        d = pd.read_csv(month_file(region, ym))
        d["t"] = pd.to_datetime(d.SETTLEMENTDATE, format="%Y/%m/%d %H:%M:%S")
        step = d.t.diff().median()  # 30 min or 5 min
        d["date"] = (d.t - step).dt.normalize()
        parts.append(d.groupby("date").agg(rrp=("RRP", "mean"), demand_mw=("TOTALDEMAND", "mean")))
    out = pd.concat(parts).groupby(level=0).mean()
    out["demand"] = out.demand_mw * 24
    return out[["rrp", "demand"]]


def weather(a: pd.Timestamp, b: pd.Timestamp) -> pd.DataFrame:
    def get(place: str, variables: str) -> dict:
        lat, lon = PLACES[place]
        r = session.get(METEO.format(lat=lat, lon=lon, a=a.date(), b=b.date(), vars=variables), timeout=120)
        r.raise_for_status()
        time.sleep(1.0)
        return r.json()["daily"]
    m = get("mel", "temperature_2m_max,temperature_2m_min,precipitation_sum,shortwave_radiation_sum,cloud_cover_mean,wind_speed_10m_mean")
    out = pd.DataFrame({"date": pd.to_datetime(m["time"]), "max_temperature": m["temperature_2m_max"],
                        "min_temperature": m["temperature_2m_min"], "rainfall": m["precipitation_sum"],
                        "solar_exposure": m["shortwave_radiation_sum"], "cloud_cover": m["cloud_cover_mean"],
                        "wind_mel": m["wind_speed_10m_mean"]}).set_index("date")
    for place in ("wvic", "sa"):
        w = get(place, "wind_speed_100m_mean")
        out[f"wind_{place}"] = w.get("wind_speed_100m_mean") or [None] * len(out)
    return out


def main() -> None:
    import holidays
    (DATA / "aemo").mkdir(parents=True, exist_ok=True)
    end = (pd.Timestamp.today().normalize().replace(day=1) - pd.Timedelta(days=1))  # last day of the last full month
    months = [p.strftime("%Y%m") for p in pd.period_range(START, end, freq="M")]
    cols = {}
    for region in REGIONS:
        d = region_daily(region, months)
        key = region[:-1].lower()
        cols[f"{key}_rrp"] = d.rrp
        if region == "VIC1":
            cols["vic_demand"] = d.demand
        print(region, len(d), "days")
    df = pd.DataFrame(cols)
    df = df[(df.index >= START) & (df.index <= end)]
    df = df.join(weather(START, end), how="left")
    vic = holidays.country_holidays("AU", subdiv="VIC", years=range(START.year, end.year + 1))
    df["holiday"] = [int(d in vic) for d in df.index.date]
    df.index.name = "date"
    full = pd.date_range(START, end, freq="D")
    missing = full.difference(df.index)
    df = df.reindex(full).interpolate(limit=3)
    df.index.name = "date"
    df.to_parquet(DATA / "daily.parquet")
    # check against the Kaggle file on the overlap
    k = pd.read_csv(ROOT / "raw_data" / "complete_dataset.csv", parse_dates=["date"]).set_index("date")
    both = df.join(k[["RRP", "demand", "max_temperature", "holiday"]], rsuffix="_kaggle", how="inner")
    check = {"days": len(df), "from": str(df.index.min().date()), "to": str(df.index.max().date()), "missing_days_filled": len(missing),
             "overlap_days": len(both),
             "rrp_corr": float(both.vic_rrp.corr(both.RRP)), "rrp_mae": float((both.vic_rrp - both.RRP).abs().mean()),
             "demand_corr": float(both.vic_demand.corr(both.demand_kaggle if "demand_kaggle" in both else both.demand)),
             "max_temp_corr": float(both.max_temperature.corr(both.max_temperature_kaggle)),
             "holiday_agreement": float((both.holiday == both.holiday_kaggle.map({"Y": 1, "N": 0})).mean())}
    (DATA / "daily_check.json").write_text(json.dumps(check, indent=1))
    print(json.dumps(check, indent=1))
    print(df.describe().T[["mean", "min", "max"]].round(1).to_string())


if __name__ == "__main__":
    main()
