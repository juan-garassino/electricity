"""Train a PPO agent on the battery and compare it with the reference policies.

    python -m electricity.battery.train --steps 500000

Years are split in order: train, then one year to validate, then one to test.
Every policy is scored on the same week-long episodes of the test year, each
starting half full, and every policy that sees a forecast sees the same one.

Policies, from ceiling to floor:
  optimal      knows the week's prices in advance (not achievable)
  mpc          re-plans every half-hour against the price forecast
  ppo          the learned agent, given the same forecast as input
  threshold    buys below / sells above quantiles of last week's prices
  idle         does nothing
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

from .baselines import optimal_schedule, run_mpc, run_schedule, run_threshold
from .env import STEPS_PER_DAY, Battery, BatteryEnv
from .forecast import WEEK, PriceForecaster


def cross_fitted_forecast(prices: np.ndarray, folds: int = 4, seed: int = 0) -> np.ndarray:
    """Forecasts for a span where each block is predicted by a model fitted on the others.

    Without this the training forecasts would be in-sample, sharper than anything
    the agent sees later.
    """
    lookahead = STEPS_PER_DAY
    out = np.full((len(prices), lookahead), np.nan)
    edges = np.linspace(WEEK, len(prices), folds + 1).astype(int)
    for lo, hi in zip(edges[:-1], edges[1:]):
        # Leave a week's gap each side so lag features of the held-out block stay unseen.
        others = np.concatenate([prices[: max(lo - WEEK, 0)], prices[min(hi + WEEK, len(prices)) :]])
        out[lo:hi] = PriceForecaster(seed=seed).fit(others).predict(prices, lo, hi)[lo:hi]
    return out


def week_starts(first: int, last: int) -> np.ndarray:
    """Start indices of consecutive whole weeks inside [first, last)."""
    return np.arange(first, last - WEEK + 1, WEEK)


def run_agent(model, env: BatteryEnv, start: int) -> float:
    obs, _ = env.reset(options={"start": int(start)})
    total, done = 0.0, False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, _, done, info = env.step(action)
        total += info["profit"]
    return total


def evaluate(
    prices: np.ndarray,
    forecast: np.ndarray,
    starts: np.ndarray,
    battery: Battery,
    agent=None,
    lookahead: int = STEPS_PER_DAY,
    history: int = STEPS_PER_DAY,
    mpc: bool = True,
) -> Dict[str, float]:
    """Mean profit per week ($) of each policy over the episodes starting at ``starts``."""
    soc0 = battery.initial_soc * battery.capacity_mwh
    totals: Dict[str, list] = {"optimal": [], "threshold": [], "idle": []}
    if mpc:
        totals["mpc"] = []
    env = None
    if agent is not None:
        totals["ppo"] = []
        env = BatteryEnv(prices, battery, episode_days=7, history=history, lookahead=lookahead,
                         forecast=forecast, random_start=False)
    for start in starts:
        week = prices[start : start + WEEK]
        totals["optimal"].append(run_schedule(week, optimal_schedule(week, battery, soc0), battery, soc0)[0])
        totals["threshold"].append(run_threshold(week, prices[:start], battery, soc0))
        totals["idle"].append(0.0)
        if mpc:
            totals["mpc"].append(
                run_mpc(week, forecast[start : start + WEEK], battery, soc0, horizon=lookahead)
            )
        if agent is not None:
            totals["ppo"].append(run_agent(agent, env, start))
    return {name: float(np.mean(values)) for name, values in totals.items()}


def train_ppo(
    prices: np.ndarray,
    forecast: np.ndarray,
    battery: Battery,
    steps: int,
    lookahead: int = STEPS_PER_DAY,
    history: int = STEPS_PER_DAY,
    seed: int = 0,
    n_envs: int = 4,
    gamma: float = 0.99,
    on_checkpoint: Optional[Callable] = None,
    checkpoints: int = 10,
    verbose: int = 0,
):
    """PPO on week-long episodes drawn at random from ``prices``.

    ``on_checkpoint(model, steps_done)`` is called before training (0 steps) and then
    ``checkpoints`` times during it.
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    def make():
        return BatteryEnv(prices, battery, episode_days=7, history=history, lookahead=lookahead,
                          forecast=forecast, shaped=True)

    # Price spikes make rewards span four orders of magnitude; normalising and
    # clipping them keeps one spike from swamping a whole update.
    envs = VecNormalize(DummyVecEnv([make] * n_envs), norm_obs=False, norm_reward=True,
                        clip_reward=10.0, gamma=gamma)
    model = PPO(
        "MlpPolicy", envs, seed=seed, verbose=verbose,
        n_steps=WEEK, batch_size=WEEK, gamma=gamma, gae_lambda=0.95, ent_coef=0.005,
        learning_rate=3e-4, policy_kwargs=dict(net_arch=[128, 128]),
    )
    chunk = max(steps // checkpoints, n_envs * WEEK)
    done = 0
    if on_checkpoint is not None:
        on_checkpoint(model, 0)  # the untrained agent, as a reference point
    while done < steps:
        model.learn(chunk, reset_num_timesteps=False)
        done += chunk
        if on_checkpoint is not None:
            on_checkpoint(model, done)
    return model


def main() -> None:
    from ..aemo import load_half_hourly

    parser = argparse.ArgumentParser(description="Battery arbitrage: PPO against reference policies")
    parser.add_argument("--start", default="2015-01")
    parser.add_argument("--end", default="2020-12")
    parser.add_argument("--region", default="VIC1")
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/battery")
    args = parser.parse_args()

    data = load_half_hourly(args.start, args.end, args.region)
    prices = data["price"].to_numpy()
    # a settlement time names the END of its half-hour; the year is that of its start
    years = (data.index - pd.Timedelta(minutes=30)).year.to_numpy()
    test_year, val_year = years.max(), years.max() - 1
    train_end = int(np.argmax(years >= val_year))
    val_end = int(np.argmax(years >= test_year))
    print(f"train to {data.index[train_end - 1]}, validate {val_year}, test {test_year}")

    forecaster = PriceForecaster(seed=args.seed).fit(prices[:train_end])
    forecast = forecaster.predict(prices)
    # The agent must not train on forecasts made by a model that saw those prices.
    forecast[:train_end] = cross_fitted_forecast(prices[:train_end], seed=args.seed)
    known = ~np.isnan(forecast[:, 0])
    for name, lo, hi in (("validate", train_end, val_end), ("test", val_end, len(prices))):
        rows = np.arange(lo, hi)[known[lo:hi]]
        mae = np.mean(np.abs(forecast[rows, 0] - prices[rows]))
        print(f"forecast, {name}: next-half-hour MAE {mae:.2f} $/MWh")

    battery = Battery()
    val_starts = week_starts(train_end, val_end)
    test_starts = week_starts(val_end, len(prices))
    os.makedirs(args.out, exist_ok=True)
    best = {"profit": -np.inf}

    def keep_best(model, steps_done):
        profit = evaluate(prices, forecast, val_starts, battery, agent=model, mpc=False)["ppo"]
        print(f"  {steps_done:>9,} steps: validation profit {profit:8.2f} $/week")
        if profit > best["profit"]:
            best["profit"] = profit
            model.save(os.path.join(args.out, "best"))

    # The first week has no forecast, so training starts after it.
    train_ppo(prices[WEEK:train_end], forecast[WEEK:train_end], battery, args.steps,
              seed=args.seed, on_checkpoint=keep_best)

    from stable_baselines3 import PPO

    agent = PPO.load(os.path.join(args.out, "best"))
    results = evaluate(prices, forecast, test_starts, battery, agent=agent)
    print(f"\nTest year {test_year}: mean profit per week, 1 MW / 2 MWh battery")
    for name, value in sorted(results.items(), key=lambda kv: -kv[1]):
        print(f"  {name:10} {value:9.2f} $   ({value / results['optimal']:6.1%} of optimal)")
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump({"test_year": int(test_year), "weeks": len(test_starts), "steps": args.steps,
                   "profit_per_week": results}, fh, indent=1)


if __name__ == "__main__":
    main()
