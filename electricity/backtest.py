"""Walk-forward backtest of daily price forecasts.

    python -m electricity.backtest --csv raw_data/complete_dataset.csv

The data is replayed in order. At each refit date every model is trained on
everything before it and scored on the next block of days, for each horizon.
Point forecasts are scored against a seasonal-naive forecast (the price seven
days before the target day); interval forecasts by coverage and pinball loss.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import load_daily, make_supervised, squash, unsquash


@dataclass
class BacktestConfig:
    horizons: Sequence[int] = (1, 2, 3, 4, 5, 6, 7)
    initial_train_days: int = 1095
    step_days: int = 30
    models: Sequence[str] = ("naive", "seasonal_naive", "ridge", "gbm")
    interval: float = 0.8  # nominal coverage of the forecast interval; 0 turns intervals off
    calibration_days: int = 180
    seed: int = 0


# --- point models: fit(X, y_squashed) -> predict(X) in $/MWh -------------------------------


def _fit_ridge(X, y, seed):
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12))).fit(X, y)
    return lambda Z: unsquash(model.predict(Z))


def _fit_gbm(X, y, seed):
    model = HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=seed
    ).fit(X, y)
    return lambda Z: unsquash(model.predict(Z))


LEARNED: Dict[str, Callable] = {"ridge": _fit_ridge, "gbm": _fit_gbm}


def _naive(X: pd.DataFrame, horizon: int) -> np.ndarray:
    return unsquash(X["price_lag0"].to_numpy())


def _seasonal_naive(X: pd.DataFrame, horizon: int) -> np.ndarray:
    """The price on the same weekday, the latest one known at the origin."""
    lag = (7 - horizon) % 7  # target is t+h; t+h-7 is ``7-h`` days before the origin
    if f"price_lag{lag}" not in X:
        raise ValueError(f"seasonal naive needs price_lag{lag}; horizon {horizon} is not supported")
    return unsquash(X[f"price_lag{lag}"].to_numpy())


BASELINES: Dict[str, Callable] = {"naive": _naive, "seasonal_naive": _seasonal_naive}


# --- intervals: quantile regression, widened by split-conformal calibration ---------------


def _fit_interval(X, y, coverage: float, calibration_days: int, seed: int):
    """Conformalised quantile regression. Returns predict(X) -> (low, high) in $/MWh."""
    alpha = 1.0 - coverage
    fit_X, fit_y = X.iloc[:-calibration_days], y[:-calibration_days]
    cal_X, cal_y = X.iloc[-calibration_days:], y[-calibration_days:]

    def quantile_model(q):
        return HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=150, learning_rate=0.05, max_depth=3,
            random_state=seed,
        ).fit(fit_X, fit_y)

    low, high = quantile_model(alpha / 2), quantile_model(1 - alpha / 2)
    miss = np.maximum(low.predict(cal_X) - cal_y, cal_y - high.predict(cal_X))
    n = len(miss)
    widen = np.quantile(miss, min(1.0, np.ceil((n + 1) * coverage) / n))

    def predict(Z):
        lo, hi = low.predict(Z) - widen, high.predict(Z) + widen
        return unsquash(np.minimum(lo, hi)), unsquash(np.maximum(lo, hi))

    return predict


def pinball(y, q_pred, q: float) -> float:
    diff = np.asarray(y) - np.asarray(q_pred)
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


# --- the walk ------------------------------------------------------------------------------


@dataclass
class BacktestResult:
    predictions: pd.DataFrame  # one row per (origin, horizon): actual + one column per model
    config: BacktestConfig = field(repr=False, default=None)

    def summary(self) -> pd.DataFrame:
        """MAE, median absolute error and skill against seasonal naive, per model and horizon."""
        rows = []
        models = [m for m in self.config.models if m in self.predictions]
        for horizon, block in self.predictions.groupby("horizon"):
            base = np.abs(block["actual"] - block["seasonal_naive"]).mean()
            for model in models:
                err = np.abs(block["actual"] - block[model])
                rows.append(
                    dict(horizon=horizon, model=model, mae=err.mean(), median_ae=err.median(),
                         skill=1.0 - err.mean() / base, n=len(block))
                )
        return pd.DataFrame(rows)

    def interval_summary(self) -> pd.DataFrame:
        if "low" not in self.predictions:
            return pd.DataFrame()
        alpha = 1.0 - self.config.interval
        rows = []
        for horizon, b in self.predictions.groupby("horizon"):
            inside = (b["actual"] >= b["low"]) & (b["actual"] <= b["high"])
            rows.append(
                dict(horizon=horizon, nominal=self.config.interval, coverage=inside.mean(),
                     mean_width=(b["high"] - b["low"]).mean(),
                     median_width=(b["high"] - b["low"]).median(),
                     pinball_low=pinball(b["actual"], b["low"], alpha / 2),
                     pinball_high=pinball(b["actual"], b["high"], 1 - alpha / 2))
            )
        return pd.DataFrame(rows)


def walk_forward(df: pd.DataFrame, config: BacktestConfig = BacktestConfig()) -> BacktestResult:
    """Expanding-window backtest. ``df`` is the frame from ``load_daily``."""
    if "seasonal_naive" not in config.models:
        raise ValueError("seasonal_naive must be among the models: skill is measured against it")
    frames: List[pd.DataFrame] = []
    for horizon in config.horizons:
        X, y = make_supervised(df, horizon)
        y_fit = squash(y.to_numpy())
        target_date = X.index + pd.Timedelta(days=horizon)
        start = config.initial_train_days
        if start >= len(X):
            raise ValueError("not enough history for one test block")
        while start < len(X):
            stop = min(start + config.step_days, len(X))
            cutoff = X.index[start]
            # Train only on rows whose target day is already in the past at the cutoff.
            train = np.asarray(target_date < cutoff)
            test = slice(start, stop)
            block = pd.DataFrame(
                {"origin": X.index[test], "horizon": horizon, "actual": y.to_numpy()[test]}
            )
            for name in config.models:
                if name in BASELINES:
                    block[name] = BASELINES[name](X.iloc[test], horizon)
                else:
                    block[name] = LEARNED[name](X[train], y_fit[train], config.seed)(X.iloc[test])
            if config.interval and train.sum() > 2 * config.calibration_days:
                low, high = _fit_interval(
                    X[train], y_fit[train], config.interval, config.calibration_days, config.seed
                )(X.iloc[test])
                block["low"], block["high"] = low, high
            frames.append(block)
            start = stop
    return BacktestResult(pd.concat(frames, ignore_index=True), config)


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward backtest of daily price forecasts")
    parser.add_argument("--csv", default="raw_data/complete_dataset.csv")
    parser.add_argument("--horizons", default="1,2,3,4,5,6,7")
    parser.add_argument("--initial-train-days", type=int, default=1095)
    parser.add_argument("--step-days", type=int, default=30)
    parser.add_argument("--interval", type=float, default=0.8)
    parser.add_argument("--out", default=None, help="write predictions (csv) and summary (json) here")
    args = parser.parse_args()

    config = BacktestConfig(
        horizons=tuple(int(h) for h in args.horizons.split(",")),
        initial_train_days=args.initial_train_days, step_days=args.step_days,
        interval=args.interval,
    )
    result = walk_forward(load_daily(args.csv), config)
    summary = result.summary()
    pd.set_option("display.width", 120)
    print("\nMean absolute error, $/MWh (rows: horizon in days)")
    print(summary.pivot(index="horizon", columns="model", values="mae").round(2))
    print("\nMedian absolute error, $/MWh")
    print(summary.pivot(index="horizon", columns="model", values="median_ae").round(2))
    print("\nSkill against seasonal naive (1 = perfect, 0 = no better, below 0 = worse)")
    print(summary.pivot(index="horizon", columns="model", values="skill").round(3))
    intervals = result.interval_summary()
    if len(intervals):
        print(f"\n{config.interval:.0%} forecast interval")
        print(intervals.set_index("horizon").round(3))
    if args.out:
        import os

        os.makedirs(args.out, exist_ok=True)
        result.predictions.to_csv(os.path.join(args.out, "predictions.csv"), index=False)
        with open(os.path.join(args.out, "summary.json"), "w") as fh:
            json.dump({"point": summary.to_dict("records"),
                       "interval": intervals.to_dict("records")}, fh, indent=1)


if __name__ == "__main__":
    main()
