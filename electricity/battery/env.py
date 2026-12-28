"""A grid battery trading on half-hourly prices.

Each step is one half-hour. The agent chooses a power between full charge and
full discharge; the battery buys or sells that energy at the interval's price.

Physics: energy capacity, power limit, charging and discharging losses, and a
wear cost per MWh moved through the battery.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import gymnasium as gym
import numpy as np

DT = 0.5  # hours per step
STEPS_PER_DAY = 48


@dataclass
class Battery:
    capacity_mwh: float = 2.0
    power_mw: float = 1.0
    charge_efficiency: float = 0.92
    discharge_efficiency: float = 0.92
    wear_cost: float = 5.0  # $ per MWh charged or discharged at the terminals
    initial_soc: float = 0.5  # fraction of capacity

    def step(self, soc_mwh: float, action: float, price: float):
        """Apply ``action`` in [-1, 1] (charge < 0 < discharge) for one half-hour.

        Returns (new stored energy, profit in $, energy at the grid in MWh:
        positive = sold). The action is clipped to what the battery can do.
        """
        action = float(np.clip(action, -1.0, 1.0))
        if action >= 0:  # discharge
            grid = min(action * self.power_mw * DT, soc_mwh * self.discharge_efficiency)
            soc = soc_mwh - grid / self.discharge_efficiency
        else:  # charge
            room = (self.capacity_mwh - soc_mwh) / self.charge_efficiency
            grid = -min(-action * self.power_mw * DT, room)
            soc = soc_mwh - grid * self.charge_efficiency
        profit = grid * price - abs(grid) * self.wear_cost
        return min(max(soc, 0.0), self.capacity_mwh), profit, grid


class BatteryEnv(gym.Env):
    """Episodes are runs of consecutive days drawn from a price series.

    Observation: state of charge, time of day (sin, cos), day of week (sin, cos),
    then the last ``history`` prices and, if given, a price forecast for the next
    ``lookahead`` half-hours. Prices are squashed with asinh so spikes stay finite.

    Reward: profit of the step in $, divided by ``reward_scale``. Energy left in
    the battery at the end is worth nothing, so the agent must sell it.

    ``shaped`` adds a training aid: stored energy is credited at the recent
    average price, so buying is not punished until the sale many steps later.
    The credit is the change in a potential of the state, which leaves the best
    policy unchanged. ``info["profit"]`` is always the real money.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        prices: np.ndarray,
        battery: Optional[Battery] = None,
        episode_days: int = 7,
        history: int = 48,
        lookahead: int = 0,
        forecast: Optional[np.ndarray] = None,
        random_start: bool = True,
        price_scale: float = 50.0,
        reward_scale: float = 100.0,
        shaped: bool = False,
    ):
        self.prices = np.asarray(prices, dtype=np.float64)
        self.battery = battery or Battery()
        self.episode_steps = episode_days * STEPS_PER_DAY
        self.history, self.lookahead = history, lookahead
        if lookahead and forecast is None:
            raise ValueError("lookahead needs a forecast: an array (T, >=lookahead) of prices")
        self.forecast = None if forecast is None else np.asarray(forecast, dtype=np.float64)
        self.random_start = random_start
        self.price_scale, self.reward_scale = price_scale, reward_scale
        self.shaped = shaped
        if len(self.prices) < history + self.episode_steps:
            raise ValueError("price series is shorter than one episode plus its history")
        n_obs = 5 + history + lookahead
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n_obs,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        self._t = self._end = 0
        self._soc = 0.0

    def _squash(self, price):
        return np.arcsinh(np.asarray(price) / self.price_scale)

    def _obs(self) -> np.ndarray:
        t = self._t
        tod = 2 * np.pi * (t % STEPS_PER_DAY) / STEPS_PER_DAY
        dow = 2 * np.pi * ((t // STEPS_PER_DAY) % 7) / 7
        parts = [
            [self._soc / self.battery.capacity_mwh, np.sin(tod), np.cos(tod), np.sin(dow), np.cos(dow)],
            self._squash(self.prices[t - self.history : t]),  # prices already settled
        ]
        if self.lookahead:
            parts.append(self._squash(self.forecast[t, : self.lookahead]))
        return np.concatenate(parts).astype(np.float32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        first, last = self.history, len(self.prices) - self.episode_steps
        if options and "start" in options:
            start = int(options["start"])
        elif self.random_start:
            # whole days only, so time-of-day features line up
            start = first + STEPS_PER_DAY * int(self.np_random.integers(0, (last - first) // STEPS_PER_DAY + 1))
        else:
            start = first
        if not first <= start <= last:
            raise ValueError(f"start {start} is outside [{first}, {last}]")
        self._t, self._end = start, start + self.episode_steps
        self._soc = self.battery.initial_soc * self.battery.capacity_mwh
        return self._obs(), {}

    def _stored_value(self) -> float:
        recent = self.prices[self._t - self.history : self._t]
        return self._soc * self.battery.discharge_efficiency * float(np.median(recent))

    def step(self, action):
        price = self.prices[self._t]
        before = self._stored_value() if self.shaped else 0.0
        self._soc, profit, grid = self.battery.step(self._soc, float(np.asarray(action).ravel()[0]), price)
        self._t += 1
        done = self._t >= self._end
        reward = profit
        if self.shaped:
            reward += (0.0 if done else self._stored_value()) - before
        obs = self._obs() if not done else np.zeros(self.observation_space.shape, dtype=np.float32)
        return obs, reward / self.reward_scale, False, done, {"profit": profit, "grid_mwh": grid, "price": price, "soc_mwh": self._soc}
