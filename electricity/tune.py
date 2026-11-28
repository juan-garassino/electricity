"""Next-day price: naive baselines, ridge, LightGBM (random search) and the repo's standard network on one fixed test set.

    uv run --extra train python -m electricity.tune            # everything
    uv run --extra train python -m electricity.tune --no-nn    # skip the network
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import resource
import tempfile
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import ParameterSampler, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from electricity.data import DataConfig, SupervisedDataset
from electricity.preprocessing import build_preprocessing_pipeline

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
SPACE = {"objective": ["l1", "l2", "huber"], "learning_rate": [0.02, 0.05, 0.1], "num_leaves": [4, 8, 15, 31],
         "min_child_samples": [10, 20, 40], "colsample_bytree": [0.3, 0.6, 1.0], "reg_lambda": [0, 1, 10],
         "n_estimators": [150, 300, 600]}


def load(horizon: int) -> tuple[pd.DataFrame, np.ndarray]:
    raw = pd.read_csv(ROOT / "raw_data" / "complete_dataset.csv")
    with contextlib.redirect_stdout(io.StringIO()):
        df = build_preprocessing_pipeline().fit_transform(raw)
        X, y, _ = SupervisedDataset(DataConfig(horizon=horizon)).create_supervised_data(df)
    assert (X.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all(), "there are missing days"
    return X.astype(float), y.ravel()


def scores(y, p, spike: float) -> dict:
    calm = y <= spike
    return {"mae": float(np.abs(y - p).mean()), "mae_without_spikes": float(np.abs(y - p)[calm].mean()),
            "rmse": float(np.sqrt(((y - p) ** 2).mean()))}


def bootstrap_diff(y, a, b, block: int = 7, n: int = 2000) -> list[float]:
    """95% interval of MAE (b - a), resampling blocks of whole weeks."""
    d = np.abs(y - b) - np.abs(y - a)
    rng, k = np.random.default_rng(SEED), int(np.ceil(len(d) / block))
    start = rng.integers(0, len(d) - block + 1, (n, k))
    return [float(v) for v in np.percentile(d[start[..., None] + np.arange(block)].mean(axis=(1, 2)), [2.5, 97.5])]


def gbm(**p) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(random_state=SEED, verbosity=-1, n_jobs=4, subsample=0.8, subsample_freq=1, **p)


def search(X, y, trials: int) -> tuple[dict, float]:
    cv, best = TimeSeriesSplit(4, test_size=len(X) // 9), (None, np.inf)
    for p in ParameterSampler(SPACE, trials, random_state=SEED):
        mae = np.mean([np.abs(y[b] - gbm(**p).fit(X.iloc[a], y[a]).predict(X.iloc[b])).mean() for a, b in cv.split(X)])
        if mae < best[1]:
            best = (p, float(mae))
    return best


def network(X, y, n_val: int, X_test) -> np.ndarray:
    """The repo's standard network, unchanged; the last n_val days only stop the training early."""
    from electricity.model import EnergyPricePredictor, ModelConfig
    s = StandardScaler().fit(X[:-n_val])
    A, V, T = (s.transform(d).astype("float32") for d in (X[:-n_val], X[-n_val:], X_test))
    with contextlib.redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as tmp:
        net = EnergyPricePredictor(ModelConfig())
        net.train((A, y[:-n_val, None].astype("float32")), (V, y[-n_val:, None].astype("float32")), f"{tmp}/best.keras")
        return net.model.predict(T, verbose=0).ravel()


def main() -> None:
    ap = argparse.ArgumentParser(description="Tune the next-day price forecast")
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--no-nn", action="store_true")
    args = ap.parse_args()

    X, y = load(args.horizon)
    n_test = int(0.1 * len(X))
    Xf, yf, Xt, yt = X[:-n_test], y[:-n_test], X[-n_test:], y[-n_test:]
    spike = float(np.quantile(yf, 0.99))
    new = [c for c in X if c == "RRP" or c.endswith(f"_t+{args.horizon}")]
    old = [c for c in X if c not in new]

    t0 = time.perf_counter()
    params, cv_mae = search(Xf, yf, args.trials)
    params_old, cv_old = search(Xf[old], yf, args.trials)
    search_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    model = gbm(**params).fit(Xf, yf)
    fit_s = time.perf_counter() - t0

    week = X["RRP"].shift(7 - args.horizon).to_numpy()[-n_test:]  # same weekday as the target, one week earlier
    p = {"naive: today's price": Xt["RRP"].to_numpy(), "naive: same weekday last week": week,
         "naive: mean of 7 days": Xt["RRP_roll7_mean"].to_numpy(),
         "ridge": make_pipeline(StandardScaler(), Ridge(100.0)).fit(Xf, yf).predict(Xt),
         "LightGBM, old features": gbm(**params_old).fit(Xf[old], yf).predict(Xt[old]),
         "LightGBM, fixed features": model.predict(Xt)}
    if not args.no_nn:
        p["standard network, old features"] = network(Xf[old], yf, n_test, Xt[old])
        p["standard network, fixed features"] = network(Xf, yf, n_test, Xt)
    shuffled = np.random.default_rng(SEED).permutation(yf)
    leak = float(np.abs(yt - gbm(**params).fit(Xf, shuffled).predict(Xt)).mean())
    best = p["LightGBM, fixed features"]
    out = {"days": {"all": len(X), "fit": len(Xf), "test": len(Xt), "test_from": str(Xt.index[0].date()), "test_to": str(Xt.index[-1].date())},
           "added_features": new, "params": params, "cv_mae": cv_mae, "cv_mae_old_features": cv_old, "search_seconds": search_s,
           "fit_seconds": fit_s, "peak_ram_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, "spike_above": spike,
           "spike_days_in_test": int((yt > spike).sum()), "test": {k: scores(yt, v, spike) for k, v in p.items()},
           "mae_diff_vs_naive_ci95": {k: bootstrap_diff(yt, p[k], best) for k in p if k.startswith("naive")},
           "mae_diff_vs_old_features_ci95": bootstrap_diff(yt, p["LightGBM, old features"], best), "shuffled_target_mae": leak}
    (ROOT / "results" / "tune.json").write_text(json.dumps(out, indent=2))
    print(pd.DataFrame(out["test"]).T.round(2).to_string())
    print(json.dumps({k: v for k, v in out.items() if k != "test"}, indent=1))


if __name__ == "__main__":
    main()
