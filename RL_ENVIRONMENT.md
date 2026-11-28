# PPO energy-shifting environment

This repository includes a Gymnasium environment and a Stable-Baselines3 PPO
runner for shifting flexible household electricity use across a 24-hour day.
The daily total energy is kept equal to the original profile; shifts are limited
by the configured flexibility bounds. The objective uses the dashboard's
time-of-use tariff and an illustrative time-varying carbon-intensity profile.

## Setup and run

From the repository root, using Python 3.11:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-rl.txt
python -m backend.rl_environment
```

By default, the runner reads
`dataset/household_power_consumption.txt`, trains for 20,000 PPO steps, saves
`backend/models/energy_shift_ppo.zip`, and reports baseline-versus-policy cost
and carbon totals for up to 30 complete days. Training settings can be changed,
for example:

```powershell
python -m backend.rl_environment --timesteps 50000 --evaluation-days 14
```

The reusable `EnergyShiftEnv` class and `load_hourly_load` helper are also
available from `backend.rl_environment`. The carbon signal is an illustrative
synthetic profile because the household dataset does not contain grid-carbon
measurements. Evaluation results are demonstrations on the bundled historical
load data, not a guarantee of savings on future consumption.

The RL dependencies are kept in `requirements-rl.txt` so deployments of the
existing forecasting dashboard do not need to install PyTorch and PPO packages.
