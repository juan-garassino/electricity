"""Half-hourly price forecasts for the next day, for planning and as agent input.

``forecast[t, k]`` is the price expected for step ``t + k``, using only prices
settled before step ``t``. One gradient-boosted model serves every lead time:
the lead ``k`` is a feature.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .env import STEPS_PER_DAY

WEEK = 7 * STEPS_PER_DAY
SCALE = 50.0


def _squash(x):
    return np.arcsinh(np.asarray(x, dtype=float) / SCALE)


def _features(prices: np.ndarray, t: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Features for forecasting step ``t + k`` when ``prices[:t]`` is known. Needs t >= WEEK."""
    z = _squash(prices)
    csum = np.concatenate([[0.0], np.cumsum(z)])
    target = t + k
    tod = 2 * np.pi * (target % STEPS_PER_DAY) / STEPS_PER_DAY
    dow = (target // STEPS_PER_DAY) % 7
    day_back = target - STEPS_PER_DAY * np.ceil((k + 1) / STEPS_PER_DAY).astype(int)
    return np.column_stack(
        [
            k,
            z[t - 1],
            z[t - 2],
            z[day_back],  # same time of day, the latest one settled
            z[target - WEEK],  # same time, a week before the target
            (csum[t] - csum[t - STEPS_PER_DAY]) / STEPS_PER_DAY,
            (csum[t] - csum[t - WEEK]) / WEEK,
            np.sin(tod),
            np.cos(tod),
            dow,
            dow >= 5,
        ]
    )


def seasonal_forecast(prices: np.ndarray, lookahead: int = STEPS_PER_DAY) -> np.ndarray:
    """No model: each lead time repeats the same half-hour of the latest settled day."""
    prices = np.asarray(prices, dtype=float)
    out = np.full((len(prices), lookahead), np.nan)
    t = np.arange(STEPS_PER_DAY, len(prices))
    for k in range(lookahead):
        back = t + k - STEPS_PER_DAY * (k // STEPS_PER_DAY + 1)
        out[STEPS_PER_DAY:, k] = prices[back]
    return out


class PriceForecaster:
    def __init__(self, lookahead: int = STEPS_PER_DAY, max_rows: int = 400_000, seed: int = 0):
        self.lookahead, self.max_rows, self.seed = lookahead, max_rows, seed
        self.model = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.08, max_depth=6, random_state=seed
        )

    def fit(self, prices: np.ndarray) -> "PriceForecaster":
        prices = np.asarray(prices, dtype=float)
        rng = np.random.default_rng(self.seed)
        t = rng.integers(WEEK, len(prices) - self.lookahead, self.max_rows)
        k = rng.integers(0, self.lookahead, self.max_rows)
        self.model.fit(_features(prices, t, k), _squash(prices[t + k]))
        return self

    def predict(self, prices: np.ndarray, start: int = WEEK, stop: int | None = None) -> np.ndarray:
        """Forecast matrix (len(prices), lookahead); rows outside start..stop are NaN.

        Rows near the end forecast steps beyond the series; they are still filled.
        """
        prices = np.asarray(prices, dtype=float)
        stop = len(prices) if stop is None else stop
        padded = np.concatenate([prices, np.zeros(self.lookahead)])  # targets are never read
        out = np.full((len(prices), self.lookahead), np.nan)
        t = np.repeat(np.arange(start, stop), self.lookahead)
        k = np.tile(np.arange(self.lookahead), stop - start)
        pred = np.sinh(self.model.predict(_features(padded, t, k))) * SCALE
        out[start:stop] = pred.reshape(stop - start, self.lookahead)
        return out
