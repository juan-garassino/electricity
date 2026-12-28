"""Reference policies for the battery: the ceiling, a rule, and forecast-driven planning."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import diags, hstack, identity

from .env import DT, STEPS_PER_DAY, Battery


def optimal_schedule(prices: np.ndarray, battery: Battery, soc0_mwh: float) -> np.ndarray:
    """The most profitable schedule for known prices, as actions in [-1, 1].

    A linear programme over grid-side charge ``c``, discharge ``d`` and stored
    energy ``s`` per step: maximise sum(price * (d - c) - wear * (c + d)) with
    ``s[k] = s[k-1] + eff_c * c[k] - d[k] / eff_d`` kept inside the battery.
    """
    prices = np.asarray(prices, dtype=float)
    n = len(prices)
    if n == 0:
        return np.zeros(0)
    step_max = battery.power_mw * DT
    cost = np.concatenate(
        [prices + battery.wear_cost, -(prices - battery.wear_cost), np.zeros(n)]
    )
    eye = identity(n, format="csr")
    carry = eye - diags(np.ones(n - 1), -1, format="csr")  # s[k] - s[k-1]
    balance = hstack(
        [-battery.charge_efficiency * eye, eye / battery.discharge_efficiency, carry]
    ).tocsr()
    rhs = np.zeros(n)
    rhs[0] = soc0_mwh
    result = linprog(
        cost,
        A_eq=balance,
        b_eq=rhs,
        bounds=[(0, step_max)] * (2 * n) + [(0, battery.capacity_mwh)] * n,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"battery schedule did not solve: {result.message}")
    return (result.x[n : 2 * n] - result.x[:n]) / step_max


def threshold_policy(low: float, high: float) -> Callable:
    """Charge when the last settled price is below ``low``, discharge above ``high``."""

    def act(last_price: float) -> float:
        return -1.0 if last_price < low else (1.0 if last_price > high else 0.0)

    return act


def run_schedule(prices: np.ndarray, actions: np.ndarray, battery: Battery, soc0_mwh: float):
    """Play fixed actions against real prices. Returns (profit, final stored energy)."""
    soc, total = soc0_mwh, 0.0
    for price, action in zip(prices, actions):
        soc, profit, _ = battery.step(soc, action, price)
        total += profit
    return total, soc


def run_threshold(prices, history_prices, battery: Battery, soc0_mwh: float, low_q=0.3, high_q=0.7):
    """Thresholds are quantiles of the previous week's prices, updated daily."""
    soc, total = soc0_mwh, 0.0
    seen = list(np.asarray(history_prices, dtype=float)[-7 * STEPS_PER_DAY :])
    low = high = None
    for t, price in enumerate(prices):
        if t % STEPS_PER_DAY == 0:
            low, high = np.quantile(seen[-7 * STEPS_PER_DAY :], [low_q, high_q])
        action = threshold_policy(low, high)(seen[-1])
        soc, profit, _ = battery.step(soc, action, price)
        total += profit
        seen.append(price)
    return total


def run_mpc(
    prices: np.ndarray,
    forecast: np.ndarray,
    battery: Battery,
    soc0_mwh: float,
    horizon: int = STEPS_PER_DAY,
    replan_every: int = 1,
    end: Optional[int] = None,
) -> float:
    """Receding-horizon planning: optimise against the forecast, act, re-plan.

    ``forecast[t, k]`` is the price expected for step ``t + k``, made before
    step ``t`` settles.
    """
    soc, total = soc0_mwh, 0.0
    end = len(prices) if end is None else end
    plan, plan_at = np.zeros(0), 0
    for t in range(end):
        if (t - plan_at) >= len(plan) or (t - plan_at) % replan_every == 0:
            look = min(horizon, forecast.shape[1], end - t)
            plan, plan_at = optimal_schedule(forecast[t, :look], battery, soc), t
        soc, profit, _ = battery.step(soc, plan[t - plan_at], prices[t])
        total += profit
    return total
