"""Next-day Victorian electricity price: the whole ladder through Darts, walk-forward, on data/daily.parquet.

Every model answers the same question the same way: at the end of day t-1, forecast the average price of day t.
`historical_forecasts(forecast_horizon=1)` walks through the test days one by one, refitting every `retrain` days on
everything before (expanding window). Nothing after day t-1 is ever seen.

  inputs  past covariates (known up to yesterday): VIC demand, NSW / SA / QLD / TAS prices, Melbourne weather,
          wind at the wind farms;  future covariates (known in advance): calendar of day t, public holiday.
  target  "level" (the price) or "change" (price minus yesterday's price: "tomorrow = today" built in, the model
          learns the correction)
  ladder  baseline: tomorrow = today, same day last week
          ML: linear, LightGBM (scikit-learn estimators inside Darts SKLearnModel)
          DL from scratch: Keras MLP and PyTorch MLP (our adapters, electricity/adapters.py), TiDE (Darts, PyTorch)
          transfer learning: Chronos-Bolt, a pretrained time-series transformer, zero-shot (adapter)
          context ablation: LightGBM without the context series; oracle: + tomorrow's REAL weather (upper bound,
          not a usable model); + the day-ahead weather FORECAST actually issued the day before (Open-Meteo archive,
          2024 → only: the usable version of the oracle)
  test    "covid2020" 2020-03-13 → 2020-10-05 (the old test, to compare with results/tune.json) and "last12m"

    uv run --extra forecast python -m electricity.forecast [--only linear,lgbm] [--window last12m]
"""
from __future__ import annotations

import argparse
import json
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("forecast")
TARGET = "vic_rrp"
PAST = ["vic_demand", "nsw_rrp", "sa_rrp", "qld_rrp", "tas_rrp", "max_temperature", "min_temperature", "rainfall",
        "solar_exposure", "cloud_cover", "wind_mel", "wind_wvic", "wind_sa"]
WEATHER = ["max_temperature", "min_temperature", "rainfall", "solar_exposure", "cloud_cover", "wind_mel", "wind_wvic", "wind_sa"]
LAGS = [-1, -2, -3, -4, -5, -6, -7, -14, -21, -28]
PAST_LAGS = [-1, -2, -7]
SEED = 42


def windows(index: pd.DatetimeIndex) -> dict:
    end = index.max()
    return {"covid2020": (pd.Timestamp("2020-03-13"), pd.Timestamp("2020-10-05")),
            "last12m": (end - pd.Timedelta(days=364), end)}


def calendar(index: pd.DatetimeIndex, holiday: pd.Series) -> pd.DataFrame:
    doy, dow = index.dayofyear.to_numpy(), index.dayofweek.to_numpy()
    return pd.DataFrame({"dow_sin": np.sin(2 * np.pi * dow / 7), "dow_cos": np.cos(2 * np.pi * dow / 7),
                         "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
                         "weekend": (dow >= 5).astype(float), "holiday": holiday.to_numpy(dtype=float)}, index=index)


def models(name: str):
    """Factory: (Darts model, target, uses past covariates, uses future covariates, retrain every n days)."""
    from darts.models import LinearRegressionModel, NaiveSeasonal, SKLearnModel, TiDEModel
    from lightgbm import LGBMRegressor

    from electricity.adapters import ChronosRegressor, KerasMLPRegressor, TorchMLPRegressor
    lgbm = lambda: LGBMRegressor(objective="l1", n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=20,  # noqa: E731
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1, n_jobs=4)
    tab = dict(lags=LAGS, lags_past_covariates=PAST_LAGS, lags_future_covariates=[0], output_chunk_length=1)
    table = {
        "naive: tomorrow = today": (lambda: NaiveSeasonal(K=1), "level", False, False, False),
        "naive: same day last week": (lambda: NaiveSeasonal(K=7), "level", False, False, False),
        "linear, level": (lambda: LinearRegressionModel(**tab), "level", True, True, 30),
        "linear, change": (lambda: LinearRegressionModel(**tab), "change", True, True, 30),
        "LightGBM, level": (lambda: SKLearnModel(model=lgbm(), **tab), "level", True, True, 30),
        "LightGBM, change": (lambda: SKLearnModel(model=lgbm(), **tab), "change", True, True, 30),
        "LightGBM, change, no context": (lambda: SKLearnModel(model=lgbm(), lags=LAGS, lags_future_covariates=[0], output_chunk_length=1), "change", False, True, 30),
        "Keras MLP (adapter), change": (lambda: SKLearnModel(model=KerasMLPRegressor(), **tab), "change", True, True, 60),
        "PyTorch MLP (adapter), change": (lambda: SKLearnModel(model=TorchMLPRegressor(), **tab), "change", True, True, 60),
        "TiDE (Darts, PyTorch), level": (lambda: TiDEModel(input_chunk_length=28, output_chunk_length=1, hidden_size=64, num_encoder_layers=1,
                                                            num_decoder_layers=1, dropout=0.1, use_reversible_instance_norm=True,
                                                            n_epochs=40, batch_size=64, random_state=SEED,
                                                            pl_trainer_kwargs={"enable_progress_bar": False, "enable_model_summary": False, "logger": False}),
                                         "level", True, True, 90),
        "Chronos-Bolt zero-shot (adapter), level": (lambda: SKLearnModel(model=ChronosRegressor(context=256), lags=256, output_chunk_length=1), "level", False, False, False),
        "LightGBM, change + tomorrow's real weather (oracle)": (lambda: SKLearnModel(model=lgbm(), **tab), "change", True, "oracle", 30),
        "LightGBM, change + day-ahead weather FORECAST": (lambda: SKLearnModel(model=lgbm(), **tab), "change", True, "forecast", 30),
        "LightGBM, change + OUR weather forecast (measured data only)": (lambda: SKLearnModel(model=lgbm(), **tab), "change", True, "own", 30),
    }
    return table if name == "all" else {k: v for k, v in table.items() if k in name}


def own_weather(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, every: int = 30) -> pd.DataFrame:
    """Our own tomorrow-weather model, from measured weather only (no one else's forecast). One LightGBM per variable:
    inputs = every weather series up to yesterday (lags 1, 2, 3, 7; Melbourne and the upwind wind-farm sites, since weather
    moves west to east) + season. Walk-forward: refit every `every` days on everything before. Before `start` the observed
    weather is kept (the price model trains on it: "perfect prognosis"); from `start` on, our forecast replaces it."""
    from lightgbm import LGBMRegressor
    W = df[WEATHER].interpolate(limit_direction="both")
    X = pd.concat([W.shift(k).add_suffix(f"_lag{k}") for k in (1, 2, 3, 7)], axis=1)
    doy = df.index.dayofyear.to_numpy()
    X["doy_sin"], X["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    out = W.copy()
    days = df.loc[start:end].index
    for i in range(0, len(days), every):
        chunk = days[i:i + every]
        fit = X.index[(X.index < chunk[0])][7:]
        for col in WEATHER:
            m = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, random_state=SEED, verbose=-1, n_jobs=4)
            m.fit(X.loc[fit], W.loc[fit, col])
            out.loc[chunk, col] = m.predict(X.loc[chunk])
    return out


def block_ci(y, a, b, block=7, n=2000) -> list[float]:
    """95% interval of MAE(b) - MAE(a), resampling blocks of whole weeks (errors on nearby days are correlated)."""
    d = np.abs(y - b) - np.abs(y - a)
    rng, k = np.random.default_rng(SEED), int(np.ceil(len(d) / block))
    start = rng.integers(0, len(d) - block + 1, (n, k))
    return [float(v) for v in np.percentile(d[start[..., None] + np.arange(block)].mean(axis=(1, 2)), [2.5, 97.5])]


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="all", help="comma-separated substrings of model names")
    ap.add_argument("--window", default="covid2020,last12m")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for noisy in ("pytorch_lightning", "lightning", "lightning.pytorch", "darts"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    from darts import TimeSeries
    from darts.dataprocessing.transformers import Scaler

    df = pd.read_parquet(ROOT / "data" / "daily.parquet").asfreq("D")
    df[PAST] = df[PAST].interpolate(limit_direction="both")
    cal = calendar(df.index, df.holiday.fillna(0))
    level = TimeSeries.from_series(df[TARGET])
    change = level.diff()
    past_df = df[PAST].assign(level=df[TARGET])  # yesterday's level is context too (the change model needs the regime)
    oracle_df = pd.concat([cal, df[WEATHER].shift(0).interpolate(limit_direction="both")], axis=1)  # weather OF day t
    # the forecast issued the day before (data/weather_forecast.parquet, 2024 →); before that, training rows use the
    # observed weather ("perfect prognosis": train on actuals, predict with forecasts)
    fc = pd.read_parquet(ROOT / "data" / "weather_forecast.parquet").reindex(df.index)
    have = fc[WEATHER].notna().all(axis=1)
    fc_df = oracle_df.copy()
    fc_df.loc[have, WEATHER] = fc.loc[have, WEATHER].to_numpy()
    out_path = ROOT / "results" / "forecast.json"
    report = json.loads(out_path.read_text()) if out_path.exists() else {}
    wanted = [w.strip() for w in a.only.split(",")] if a.only != "all" else "all"
    table = models("all") if wanted == "all" else {k: v for k, v in models("all").items() if any(w in k for w in wanted)}
    for wname in a.window.split(","):
        start, end = windows(df.index)[wname]
        fit_end = start - pd.Timedelta(days=1)
        # scale covariates with statistics from before the test window only
        past_s = Scaler().fit(TimeSeries.from_dataframe(past_df[:fit_end]))
        fut_s = Scaler().fit(TimeSeries.from_dataframe(cal[:fit_end]))
        orc_s = Scaler().fit(TimeSeries.from_dataframe(oracle_df[:fit_end]))
        past = past_s.transform(TimeSeries.from_dataframe(past_df[:end]))
        fut = fut_s.transform(TimeSeries.from_dataframe(cal[:end]))
        orc = orc_s.transform(TimeSeries.from_dataframe(oracle_df[:end]))
        fcs = orc_s.transform(TimeSeries.from_dataframe(fc_df[:end]))
        fc_ok = bool(have[start:end].all())
        own = None
        if any(v[3] == "own" for v in table.values()):
            ow = own_weather(df, start, end)
            obs = df.loc[start:end, WEATHER]
            own_skill = {c: {"mae_ours": float((ow.loc[start:end, c] - obs[c]).abs().mean()),
                                            "mae_persistence": float((df[c].shift(1).loc[start:end] - obs[c]).abs().mean()),
                                            **({"mae_official": float((fc.loc[start:end, c] - obs[c]).abs().mean())} if fc_ok else {})}
                                        for c in WEATHER}
            own_df = oracle_df.copy()
            own_df[WEATHER] = ow[WEATHER].to_numpy()
            own = orc_s.transform(TimeSeries.from_dataframe(own_df[:end]))
        y_true = df.loc[start:end, TARGET].to_numpy()
        yesterday = df[TARGET].shift(1).loc[start:end].to_numpy()
        res = report.setdefault(wname, {"from": str(start.date()), "to": str(end.date()), "days": int(len(y_true)), "models": {}, "preds": {}})
        if own is not None:
            res["own_weather_skill"] = own_skill
        for name, (make, target, use_past, use_fut, retrain) in table.items():
            t0 = time.perf_counter()
            series = (level if target == "level" else change)[:end]
            kw = {}
            if use_past:
                kw["past_covariates"] = past
            if use_fut == "forecast" and not fc_ok:
                log.info("%s %s skipped: no day-ahead forecast archive for every test day", wname, name)
                continue
            if use_fut == "oracle":
                kw["future_covariates"] = orc
            elif use_fut == "forecast":
                kw["future_covariates"] = fcs
            elif use_fut == "own":
                kw["future_covariates"] = own
            elif use_fut:
                kw["future_covariates"] = fut
            model = make()
            try:
                if "Chronos" in name:  # same adapter, one batched call: the context of each test day = its previous 256 prices
                    from electricity.adapters import ChronosRegressor
                    vals, idx = df[TARGET].to_numpy(dtype=np.float32), df.index
                    rows = [idx.get_loc(d) for d in df.loc[start:end].index]
                    X = np.stack([vals[r - 256:r] for r in rows])
                    est = ChronosRegressor(context=256).fit(X, vals[rows])
                    from darts import TimeSeries as _TS
                    hf = _TS.from_series(pd.Series(est.predict(X), index=df.loc[start:end].index))
                elif retrain is False:
                    if "Chronos" in name:
                        model.fit(series[:fit_end])
                    hf = model.historical_forecasts(series, start=start, forecast_horizon=1, stride=1, retrain=False if "Chronos" in name else True,
                                                    last_points_only=True, verbose=False, show_warnings=False, **kw)
                else:
                    hf = model.historical_forecasts(series, start=start, forecast_horizon=1, stride=1, retrain=retrain,
                                                    last_points_only=True, verbose=False, show_warnings=False, **kw)
            except Exception as e:  # one model failing never stops the others
                log.exception("%s failed", name)
                res["models"][name] = {"error": str(e)[:300]}
                continue
            p = hf.to_series().reindex(df.loc[start:end].index).to_numpy()
            if target == "change":
                p = yesterday + p
            res["preds"][name] = p.tolist()
            m = {"mae": float(np.nanmean(np.abs(y_true - p))), "rmse": float(np.sqrt(np.nanmean((y_true - p) ** 2))),
                 "target": target, "retrain_every_days": retrain, "seconds": round(time.perf_counter() - t0, 1)}
            res["models"][name] = m
            log.info("%s %-55s MAE %.2f  RMSE %.2f  (%.0f s)", wname, name, m["mae"], m["rmse"], m["seconds"])
            out_path.parent.mkdir(exist_ok=True)
            out_path.write_text(json.dumps(report, indent=1))
        # paired comparisons against "tomorrow = today"
        base = res["preds"].get("naive: tomorrow = today")
        if base is not None:
            for name, p in res["preds"].items():
                if name != "naive: tomorrow = today" and "error" not in res["models"].get(name, {}):
                    res["models"][name]["mae_diff_vs_naive_ci95"] = block_ci(y_true, np.array(base), np.array(p))
        out_path.write_text(json.dumps(report, indent=1))
        print(f"\n{wname}: {start.date()} → {end.date()} ({len(y_true)} days)")
        for name, m in sorted(res["models"].items(), key=lambda kv: kv[1].get("mae", 1e9)):
            if "mae" in m:
                ci = m.get("mae_diff_vs_naive_ci95")
                print(f"  {name:58s} MAE {m['mae']:7.2f}  " + (f"vs naive [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else ""))


if __name__ == "__main__":
    main()
