import numpy as np
import pytest

from electricity.battery.baselines import optimal_schedule, run_mpc, run_schedule, run_threshold
from electricity.battery.env import DT, Battery, BatteryEnv
from electricity.battery.forecast import WEEK, PriceForecaster, seasonal_forecast


def test_battery_respects_capacity_power_and_losses():
    b = Battery(capacity_mwh=2.0, power_mw=1.0, charge_efficiency=0.9, discharge_efficiency=0.9,
                wear_cost=0.0)
    soc, profit, grid = b.step(1.0, -1.0, 50.0)  # buy half a MWh
    assert grid == pytest.approx(-0.5) and soc == pytest.approx(1.45) and profit == pytest.approx(-25)
    soc, _, grid = b.step(1.9, -1.0, 50.0)  # nearly full: only what fits
    assert soc == pytest.approx(2.0) and grid == pytest.approx(-0.1 / 0.9)
    soc, profit, grid = b.step(0.09, 1.0, 50.0)  # nearly empty: only what is there
    assert soc == pytest.approx(0.0) and grid == pytest.approx(0.081)
    assert b.step(1.0, 0.0, 50.0) == (1.0, 0.0, 0.0)


def test_round_trip_at_one_price_loses_money():
    b = Battery()
    soc, bought, _ = b.step(1.0, -1.0, 40.0)
    _, sold, _ = b.step(soc, 1.0, 40.0)
    assert bought + sold < 0


def test_optimal_schedule_is_feasible_and_a_ceiling(daily_prices):
    b = Battery()
    week = daily_prices[:WEEK]
    actions = optimal_schedule(week, b, 1.0)
    assert np.all(np.abs(actions) <= 1 + 1e-9)
    best, _ = run_schedule(week, actions, b, 1.0)
    rng = np.random.default_rng(1)
    for _ in range(20):
        assert run_schedule(week, rng.uniform(-1, 1, WEEK), b, 1.0)[0] <= best + 1e-6
    assert run_threshold(week, daily_prices[WEEK : 2 * WEEK], b, 1.0) <= best + 1e-6
    # played through the real battery, the plan earns what the solver promised
    step_max = b.power_mw * DT
    promised = np.sum(actions * step_max * week - np.abs(actions) * step_max * b.wear_cost)
    assert best == pytest.approx(promised, rel=1e-6)


def test_mpc_with_a_perfect_forecast_matches_the_ceiling_and_a_bad_one_does_not(daily_prices):
    b = Battery()
    week = daily_prices[WEEK : 2 * WEEK]
    best, _ = run_schedule(week, optimal_schedule(week, b, 1.0), b, 1.0)
    perfect = np.stack([np.resize(week[t:], WEEK) for t in range(WEEK)])
    assert run_mpc(week, perfect, b, 1.0, horizon=WEEK, replan_every=24) == pytest.approx(best, rel=1e-6)
    assert run_mpc(week, -perfect[:, :48], b, 1.0, replan_every=4) < 0.2 * best


def test_forecasts_only_use_settled_prices(daily_prices):
    lookahead = 48
    model = PriceForecaster(max_rows=20_000).fit(daily_prices)
    t = WEEK + 500
    tampered = daily_prices.copy()
    tampered[t:] = 1e4
    for forecast in (seasonal_forecast, lambda p: model.predict(p, t, t + 1)):
        assert np.allclose(forecast(daily_prices)[t], forecast(tampered)[t])
    # and it has learned the daily cycle
    pred = model.predict(daily_prices, t, t + 1)[t]
    assert np.mean(np.abs(pred - daily_prices[t : t + lookahead])) < 12


def test_env_episode_and_observation(daily_prices):
    forecast = seasonal_forecast(daily_prices)
    env = BatteryEnv(daily_prices[WEEK:], forecast=forecast[WEEK:], lookahead=48, episode_days=2)
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape and np.isfinite(obs).all()
    assert obs[0] == pytest.approx(0.5)
    steps, done = 0, False
    while not done:
        obs, reward, terminated, done, info = env.step(env.action_space.sample())
        steps += 1
        assert np.isfinite(reward) and 0.0 <= info["soc_mwh"] <= env.battery.capacity_mwh
    assert steps == 96 and not terminated


def test_env_observation_hides_the_current_price(daily_prices):
    env = BatteryEnv(daily_prices, random_start=False)
    obs, _ = env.reset()
    tampered = daily_prices.copy()
    tampered[env._t :] = 1e4
    obs2, _ = BatteryEnv(tampered, random_start=False).reset()
    assert np.array_equal(obs, obs2)


@pytest.mark.slow
def test_mini_training_learns_to_arbitrage(daily_prices):
    """A short PPO run on a clean daily cycle: profit must rise well above doing nothing."""
    from electricity.battery.train import evaluate, train_ppo, week_starts

    b = Battery()
    forecast = seasonal_forecast(daily_prices)
    starts = week_starts(WEEK, len(daily_prices))[-2:]
    curve = []

    def record(model, steps):
        curve.append(evaluate(daily_prices, forecast, starts, b, agent=model, mpc=False)["ppo"])

    model = train_ppo(daily_prices[WEEK:], forecast[WEEK:], b, steps=12_000, seed=0,
                      checkpoints=3, on_checkpoint=record)
    scores = evaluate(daily_prices, forecast, starts, b, agent=model)
    assert curve[-1] > curve[0] + 200  # far better than the untrained agent (curve[0])
    assert scores["ppo"] > 0.6 * scores["optimal"]  # and learned real arbitrage
    assert scores["optimal"] >= scores["mpc"] >= scores["threshold"] > scores["idle"]
