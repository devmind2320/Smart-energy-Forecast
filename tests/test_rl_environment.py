import numpy as np
import pandas as pd
import pytest

from backend.rl_environment import EnergyShiftEnv


def make_hourly_load(days: int = 2) -> pd.Series:
    index = pd.date_range("2024-01-01", periods=24 * days, freq="h")
    values = 1.0 + 0.3 * np.sin(2 * np.pi * index.hour / 24)
    return pd.Series(values, index=index, name="power_kw")


def test_episode_preserves_daily_energy_and_observation_space() -> None:
    env = EnergyShiftEnv(make_hourly_load())
    observation, info = env.reset(seed=2, options={"day": "2024-01-01"})
    total_power = 0.0

    assert env.observation_space.contains(observation)
    assert info["day"] == "2024-01-01"
    for action in [2, 2, 0, 1] * 6:
        observation, _, terminated, truncated, info = env.step(action)
        total_power += info["load_kw"]
        assert env.observation_space.contains(observation)
        assert not truncated
    assert terminated
    assert total_power == pytest.approx(float(env.base.sum()))
    assert info["bank_kwh"] == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(RuntimeError, match="call reset"):
        env.step(1)


def test_requested_day_must_exist() -> None:
    env = EnergyShiftEnv(make_hourly_load())
    with pytest.raises(ValueError, match="not available"):
        env.reset(options={"day": "2024-01-03"})


def test_incomplete_days_are_excluded() -> None:
    load = make_hourly_load()
    load = load.drop(pd.Timestamp("2024-01-02 12:00"))
    env = EnergyShiftEnv(load)
    assert list(env.days) == [pd.Timestamp("2024-01-01")]
