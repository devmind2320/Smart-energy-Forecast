"""PPO environment for shifting flexible household energy use."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "dataset" / "household_power_consumption.txt"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "backend" / "models" / "energy_shift_ppo"
EPISODE_HOURS = 24


def load_hourly_load(data_path: Path = DEFAULT_DATA_PATH) -> pd.Series:
    """Load household active power and return complete hourly days."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Energy dataset not found: {data_path}")

    frame = pd.read_csv(
        data_path,
        sep=";",
        usecols=["Date", "Time", "Global_active_power"],
        na_values=["?"],
        low_memory=False,
    )
    timestamps = pd.to_datetime(
        frame["Date"].astype(str) + " " + frame["Time"].astype(str),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    power = pd.to_numeric(frame["Global_active_power"], errors="coerce")
    readings = pd.Series(power.to_numpy(), index=timestamps, name="power_kw")
    readings = readings[readings.index.notna()].dropna().sort_index()
    hourly = readings.resample("h").mean().dropna()
    complete = _complete_days(hourly)
    if complete.empty:
        raise ValueError(f"No complete 24-hour days found in {data_path}")
    return complete


def _complete_days(series: pd.Series) -> pd.Series:
    """Keep contiguous, midnight-aligned days so every episode has 24 steps."""
    chunks = []
    for _, day in series.groupby(series.index.normalize()):
        if len(day) != EPISODE_HOURS:
            continue
        expected = pd.date_range(day.index[0].normalize(), periods=EPISODE_HOURS, freq="h")
        if day.index.equals(expected):
            chunks.append(day)
    if not chunks:
        return pd.Series(dtype=float, name=series.name)
    return pd.concat(chunks).sort_index()


def tariff_for_hour(hour: int) -> float:
    """Use the same time-of-use rates as the dashboard."""
    if 18 <= hour <= 22:
        return 8.0
    if 8 <= hour <= 17:
        return 6.0
    return 3.5


def _carbon_intensity(index: pd.DatetimeIndex) -> np.ndarray:
    """Return a deterministic illustrative grid-carbon profile in kg/kWh."""
    hours = index.hour.to_numpy()
    daily = 0.58 + 0.18 * np.sin(2 * np.pi * (hours - 18) / 24)
    weekend_discount = np.where(index.dayofweek.to_numpy() >= 5, 0.04, 0.0)
    return np.maximum(0.30, daily - weekend_discount)


class EnergyShiftEnv(gym.Env[np.ndarray, int]):
    """A 24-hour episode that shifts load while preserving daily energy.

    Actions are discrete: reduce, keep, or increase the current hour's load.
    Any shift must be balanced by subsequent hours, subject to configurable
    flexibility bounds. The carbon profile is illustrative, not measured data.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        hourly_load: pd.Series,
        *,
        flex_share: float = 0.30,
        max_step_frac: float = 0.20,
        smoothness_weight: float = 0.02,
        action_weight: float = 0.002,
    ) -> None:
        super().__init__()
        if not isinstance(hourly_load.index, pd.DatetimeIndex):
            raise TypeError("hourly_load must have a DatetimeIndex")
        if hourly_load.index.has_duplicates or not hourly_load.index.is_monotonic_increasing:
            raise ValueError("hourly_load timestamps must be unique and sorted")
        if hourly_load.isna().any() or (hourly_load < 0).any():
            raise ValueError("hourly_load values must be finite and non-negative")
        if not np.isfinite(hourly_load.to_numpy(dtype=float)).all():
            raise ValueError("hourly_load values must be finite and non-negative")
        if not 0 < flex_share <= 1 or not 0 < max_step_frac <= 1:
            raise ValueError("flex_share and max_step_frac must be in (0, 1]")
        if smoothness_weight < 0 or action_weight < 0:
            raise ValueError("reward weights must be non-negative")

        self.hourly_load = _complete_days(hourly_load.astype(float))
        if self.hourly_load.empty:
            raise ValueError("hourly_load must contain at least one complete hourly day")
        self.days = pd.DatetimeIndex(self.hourly_load.index.normalize().unique())
        self.flex_share = float(flex_share)
        self.max_step_frac = float(max_step_frac)
        self.smoothness_weight = float(smoothness_weight)
        self.action_weight = float(action_weight)

        hours = self.hourly_load.index.hour
        self.prices = np.asarray([tariff_for_hour(int(hour)) for hour in hours], dtype=float)
        self.carbon = _carbon_intensity(self.hourly_load.index)

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=np.array([0, -1, -1, 0, 0, 0, -1], dtype=np.float32),
            high=np.ones(7, dtype=np.float32),
            dtype=np.float32,
        )
        self.t = 0
        self.bank = 0.0

    def _build_day(self, day: pd.Timestamp) -> None:
        start = self.hourly_load.index.get_loc(day)
        self.base = self.hourly_load.iloc[start : start + EPISODE_HOURS].to_numpy(dtype=float)
        self.price_day = self.prices[start : start + EPISODE_HOURS]
        self.carbon_day = self.carbon[start : start + EPISODE_HOURS]
        if len(self.base) != EPISODE_HOURS:
            raise ValueError(f"Day {day.date()} does not contain 24 hourly readings")

        flex = self.flex_share * self.base
        self.minimum = np.maximum(0.0, self.base - flex)
        self.maximum = self.base + flex
        self.step_cap = self.max_step_frac * flex
        self.down_capacity = np.minimum(self.step_cap, self.base - self.minimum)
        self.up_capacity = np.minimum(self.step_cap, self.maximum - self.base)
        self.power = self.base.copy()
        self.bank = 0.0
        self.t = 0
        self.power_scale = max(float(self.maximum.max()), 1e-6)
        self.price_norm = self._normalize(self.price_day)
        self.carbon_norm = self._normalize(self.carbon_day)
        self.reward_weight = 0.7 * self.price_norm + 0.3 * self.carbon_norm

    @staticmethod
    def _normalize(values: np.ndarray) -> np.ndarray:
        span = float(values.max() - values.min())
        if span <= 1e-12:
            return np.zeros_like(values, dtype=float)
        return (values - values.min()) / span

    def _observation(self) -> np.ndarray:
        if self.t >= EPISODE_HOURS:
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        hour = self.t
        price_span = max(float(self.price_day.max() - self.price_day.min()), 1e-12)
        carbon_span = max(float(self.carbon_day.max() - self.carbon_day.min()), 1e-12)
        return np.array(
            [
                hour / 23.0,
                np.sin(2 * np.pi * hour / 24.0),
                np.cos(2 * np.pi * hour / 24.0),
                (self.price_day[hour] - self.price_day.min()) / price_span,
                (self.carbon_day[hour] - self.carbon_day.min()) / carbon_span,
                self.power[hour] / self.power_scale,
                np.clip(self.bank / max(float(self.step_cap.sum()), 1e-12), -1, 1),
            ],
            dtype=np.float32,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        requested_day = (options or {}).get("day")
        if requested_day is None:
            day = self.days[int(self.np_random.integers(len(self.days)))]
        else:
            day = pd.Timestamp(requested_day).normalize()
            if day not in self.days:
                raise ValueError(f"Requested day {day.date()} is not available")
        self._build_day(day)
        return self._observation(), {"day": day.strftime("%Y-%m-%d")}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.t >= EPISODE_HOURS:
            raise RuntimeError("Episode has ended; call reset() before stepping again")
        if not self.action_space.contains(action):
            raise ValueError(f"Action must be one of 0, 1, or 2; received {action!r}")

        hour = self.t
        requested_delta = (int(action) - 1) * self.step_cap[hour]
        remaining_down = float(self.down_capacity[hour + 1 :].sum())
        remaining_up = float(self.up_capacity[hour + 1 :].sum())

        # Keep the new energy bank within what later hours can still correct.
        lower = max(-self.down_capacity[hour], -remaining_up - self.bank)
        upper = min(self.up_capacity[hour], remaining_down - self.bank)
        delta = float(np.clip(requested_delta, lower, upper))
        previous_power = self.power[hour - 1] if hour else self.base[hour]
        self.power[hour] = self.base[hour] + delta
        self.bank += delta

        cost_term = self.reward_weight[hour] * self.power[hour]
        smooth_term = self.smoothness_weight * (self.power[hour] - previous_power) ** 2
        action_term = self.action_weight * abs(delta) / max(self.step_cap[hour], 1e-12)
        reward = -float(cost_term + smooth_term + action_term)

        self.t += 1
        terminated = self.t == EPISODE_HOURS
        if terminated and abs(self.bank) > 1e-6:
            raise RuntimeError(f"Daily energy balance was not maintained: {self.bank:.8f} kWh")

        info = {
            "bank_kwh": float(self.bank),
            "load_kw": float(self.power[hour]),
            "baseline_kw": float(self.base[hour]),
            "price_per_kwh": float(self.price_day[hour]),
            "carbon_kg_per_kwh": float(self.carbon_day[hour]),
        }
        return self._observation(), reward, terminated, False, info


def evaluate_policy(model: Any, env: EnergyShiftEnv, *, max_days: int = 30) -> dict[str, float]:
    """Compare a deterministic policy rollout with the same baseline days."""
    if max_days < 1:
        raise ValueError("max_days must be at least 1")
    selected_days = env.days[:max_days]
    baseline_cost = optimized_cost = baseline_carbon = optimized_carbon = 0.0

    for day in selected_days:
        observation, _ = env.reset(options={"day": day})
        done = False
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, _, done, _, _ = env.step(action)
        baseline_cost += float(np.dot(env.base, env.price_day))
        optimized_cost += float(np.dot(env.power, env.price_day))
        baseline_carbon += float(np.dot(env.base, env.carbon_day))
        optimized_carbon += float(np.dot(env.power, env.carbon_day))

    return {
        "days_evaluated": float(len(selected_days)),
        "baseline_cost": baseline_cost,
        "optimized_cost": optimized_cost,
        "cost_savings_pct": _percent_savings(baseline_cost, optimized_cost),
        "baseline_carbon_kg": baseline_carbon,
        "optimized_carbon_kg": optimized_carbon,
        "carbon_reduction_pct": _percent_savings(baseline_carbon, optimized_carbon),
    }


def _percent_savings(baseline: float, optimized: float) -> float:
    if baseline <= 0:
        return 0.0
    return 100.0 * (baseline - optimized) / baseline


def train_and_evaluate(
    *,
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    timesteps: int = 20_000,
    seed: int = 7,
    evaluation_days: int = 30,
) -> dict[str, float]:
    """Train PPO, persist the policy, and print evaluation rollout metrics."""
    if timesteps < 1:
        raise ValueError("timesteps must be at least 1")
    try:
        from stable_baselines3 import PPO
    except ImportError as exc:
        raise RuntimeError(
            "PPO dependencies are missing. Install them with: "
            "pip install -r requirements.txt -r requirements-rl.txt"
        ) from exc

    load = load_hourly_load(data_path)
    env = EnergyShiftEnv(load)
    model = PPO(
        "MlpPolicy",
        env,
        seed=seed,
        verbose=1,
        n_steps=192,
        batch_size=64,
        gamma=0.995,
        learning_rate=3e-4,
    )
    model.learn(total_timesteps=timesteps)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))

    metrics = evaluate_policy(model, env, max_days=evaluation_days)
    print(f"\nPolicy saved to: {model_path}.zip")
    print(f"Days evaluated: {int(metrics['days_evaluated'])}")
    print(
        f"Cost: INR {metrics['baseline_cost']:.2f} baseline -> "
        f"INR {metrics['optimized_cost']:.2f} PPO"
    )
    print(f"Cost savings: {metrics['cost_savings_pct']:.2f}%")
    print(
        f"Carbon: {metrics['baseline_carbon_kg']:.2f} kg baseline -> "
        f"{metrics['optimized_carbon_kg']:.2f} kg PPO"
    )
    print(f"Carbon reduction: {metrics['carbon_reduction_pct']:.2f}%")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the PPO energy-shifting agent.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Household consumption dataset")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Output PPO model path")
    parser.add_argument("--timesteps", type=int, default=20_000, help="PPO training steps")
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    parser.add_argument("--evaluation-days", type=int, default=30, help="Complete days used for evaluation")
    args = parser.parse_args()
    train_and_evaluate(
        data_path=args.data,
        model_path=args.model,
        timesteps=args.timesteps,
        seed=args.seed,
        evaluation_days=args.evaluation_days,
    )


if __name__ == "__main__":
    main()
