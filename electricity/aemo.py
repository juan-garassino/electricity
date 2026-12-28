"""Half-hourly price and demand for one NEM region, from AEMO's public archive.

    python -m electricity.aemo --start 2015-01 --end 2020-12 --region VIC1

AEMO publishes one CSV per region per month. Files are cached under
``data/aemo/`` and stitched into one frame indexed by settlement time
(the end of each half-hour interval, market time).

The market moved from 30-minute to 5-minute settlement on 1 October 2021; later
months are averaged back to half-hours so the series keeps one resolution.
"""

from __future__ import annotations

import argparse
import os
import time
import urllib.request

import pandas as pd

URL = "https://www.aemo.com.au/aemo/data/nem/priceanddemand/PRICE_AND_DEMAND_{ym}_{region}.csv"


def fetch_month(ym: str, region: str = "VIC1", cache_dir: str = "data/aemo") -> str:
    """Download one month (``ym`` like ``202001``) unless it is already cached."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"PRICE_AND_DEMAND_{ym}_{region}.csv")
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    request = urllib.request.Request(
        URL.format(ym=ym, region=region), headers={"User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        body = response.read()
    if not body.startswith(b"REGION"):
        raise RuntimeError(f"AEMO returned something other than a CSV for {ym} {region}")
    with open(path, "wb") as fh:
        fh.write(body)
    time.sleep(0.3)  # be polite to a public server
    return path


def load_half_hourly(
    start: str, end: str, region: str = "VIC1", cache_dir: str = "data/aemo"
) -> pd.DataFrame:
    """Price ($/MWh) and demand (MW) per half-hour for ``start``..``end`` (``YYYY-MM``)."""
    frames = []
    for month in pd.period_range(start, end, freq="M"):
        path = fetch_month(month.strftime("%Y%m"), region, cache_dir)
        frames.append(pd.read_csv(path, parse_dates=["SETTLEMENTDATE"]))
    raw = pd.concat(frames).rename(
        columns={"SETTLEMENTDATE": "time", "RRP": "price", "TOTALDEMAND": "demand"}
    )
    series = raw.set_index("time")[["price", "demand"]].sort_index()
    series = series[~series.index.duplicated()]
    # label="right": a settlement time names the end of its interval
    return series.resample("30min", label="right", closed="right").mean().dropna()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download AEMO half-hourly price and demand")
    parser.add_argument("--start", default="2015-01")
    parser.add_argument("--end", default="2020-12")
    parser.add_argument("--region", default="VIC1")
    parser.add_argument("--cache-dir", default="data/aemo")
    args = parser.parse_args()
    df = load_half_hourly(args.start, args.end, args.region, args.cache_dir)
    print(f"{len(df):,} half-hours, {df.index[0]} to {df.index[-1]}")
    print(df.describe().round(2))


if __name__ == "__main__":
    main()
