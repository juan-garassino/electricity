"""Leakage-safe features for daily price forecasting.

A forecast is made at the end of day ``t`` (the origin) for day ``t + h``.
Every feature uses only what is known at the origin: prices, demand and weather
up to day ``t``, plus the calendar of the target day, which is known in advance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_SCALE = 50.0  # $/MWh; the asinh transform is near-linear below this, log-like above

LAGS = (0, 1, 2, 3, 4, 5, 6, 13)
WEATHER = ("min_temperature", "max_temperature", "solar_exposure", "rainfall")


def load_daily(path: str) -> pd.DataFrame:
    """The raw daily file as a frame indexed by date, flags mapped to 0/1."""
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").set_index("date")
    df = df.asfreq("D")
    for flag in ("school_day", "holiday"):
        df[flag] = df[flag].map({"Y": 1, "N": 0}).astype(float)
    return df


def squash(price):
    """Tame spikes and negative prices: asinh keeps sign and is smooth through zero."""
    return np.arcsinh(np.asarray(price, dtype=float) / PRICE_SCALE)


def unsquash(value):
    return np.sinh(np.asarray(value, dtype=float)) * PRICE_SCALE


def make_supervised(df: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.Series]:
    """Features at each origin day and the price ``horizon`` days later.

    Rows are indexed by origin date. Rows whose features or target are missing
    (the first weeks and the last ``horizon`` days) are dropped.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1 day")
    price, demand = squash(df["RRP"]), df["demand"] / 1e5
    price = pd.Series(price, index=df.index)
    X = pd.DataFrame(index=df.index)
    for lag in LAGS:
        X[f"price_lag{lag}"] = price.shift(lag)
        X[f"demand_lag{lag}"] = demand.shift(lag)
    for window in (7, 28):
        X[f"price_mean{window}"] = price.rolling(window).mean()
        X[f"demand_mean{window}"] = demand.rolling(window).mean()
    X["price_std7"] = price.rolling(7).std()
    for col in WEATHER:
        X[col] = df[col].ffill()

    target_day = df.index + pd.Timedelta(days=horizon)
    dow = target_day.day_of_week.to_numpy()
    doy = target_day.day_of_year.to_numpy()
    for d in range(7):
        X[f"dow{d}"] = (dow == d).astype(float)
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    # The calendar of the target day is published ahead of time.
    X["holiday"] = df["holiday"].shift(-horizon)
    X["school_day"] = df["school_day"].shift(-horizon)

    y = df["RRP"].shift(-horizon).rename("target")
    keep = X.notna().all(axis=1) & y.notna()
    return X[keep], y[keep]
