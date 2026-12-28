import numpy as np
import pandas as pd
import pytest

from electricity.backtest import BacktestConfig, pinball, walk_forward
from electricity.features import load_daily, make_supervised, squash, unsquash

CSV = "raw_data/complete_dataset.csv"


@pytest.fixture(scope="module")
def daily():
    return load_daily(CSV)


def test_squash_round_trip_handles_spikes_and_negatives():
    prices = np.array([-300.0, 0.0, 25.0, 4000.0])
    assert np.allclose(unsquash(squash(prices)), prices)


@pytest.mark.parametrize("horizon", [1, 3, 7])
def test_features_never_see_the_future(daily, horizon):
    """Changing any price after the origin day must leave that origin's features unchanged."""
    X, y = make_supervised(daily, horizon)
    origin = X.index[400]
    tampered = daily.copy()
    after = tampered.index > origin
    tampered.loc[after, ["RRP", "demand", "max_temperature"]] = 9999.0
    X2, _ = make_supervised(tampered, horizon)
    pd.testing.assert_series_equal(X.loc[origin], X2.loc[origin])
    assert y.loc[origin] == daily["RRP"].loc[origin + pd.Timedelta(days=horizon)]


def test_walk_forward_scores_every_model_out_of_sample(daily):
    config = BacktestConfig(horizons=(1, 7), initial_train_days=1500, step_days=120)
    result = walk_forward(daily, config)
    preds, summary = result.predictions, result.summary()
    assert set(summary["model"]) == set(config.models)
    assert preds[list(config.models)].notna().all().all()
    assert preds["origin"].min() >= daily.index[1500]
    # seasonal naive is the yardstick, so its skill is zero by construction
    assert np.allclose(summary[summary.model == "seasonal_naive"]["skill"], 0.0)
    intervals = result.interval_summary()
    assert ((preds["low"] <= preds["high"])).all()
    assert intervals["coverage"].between(0.5, 1.0).all()


def test_seasonal_naive_is_last_weeks_price(daily):
    config = BacktestConfig(horizons=(3,), initial_train_days=1500, step_days=200,
                            models=("seasonal_naive",), interval=0)
    row = walk_forward(daily, config).predictions.iloc[10]
    target_day = row["origin"] + pd.Timedelta(days=3)
    assert row["seasonal_naive"] == pytest.approx(daily["RRP"].loc[target_day - pd.Timedelta(days=7)])
    assert row["actual"] == pytest.approx(daily["RRP"].loc[target_day])


def test_pinball_is_zero_for_a_perfect_quantile_and_asymmetric():
    y = np.array([10.0, 20.0])
    assert pinball(y, y, 0.9) == 0.0
    assert pinball(y, y - 10, 0.9) > pinball(y, y + 10, 0.9)
