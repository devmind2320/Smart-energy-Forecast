Ran terminal command: Set-Location 'D:\Web-dev\Smart-Energy-ForeCast'; Get-ChildItem -Force | Select-Object Mode,Name,Length; git status --short; Get-Content requirements.txt; Get-Content runtime.txt; Get-Content Procfile

Search for `@app\.(get|post|websocket)\("[^\"]+`

Search for ``fetchJson\("/api/[^\"]+|fetch\(`\$\{BASE_URL\}/api/[^`]+|BASE_URL|DOMContentL...``

Read 
Completed with input: {
  "path": "D:\\Web-dev\\Smart-Energy-ForeCast\\RL_ENVIRONMENT.md"
}

Search for `load_dotenv|GROQ_KEY|DATABASE_URL|MODEL_PATH|DATA_PATH|@app`

Here’s ready-to-paste content for a root `README.md`:

````markdown
# Smart Energy Forecasting and Optimization

A household energy dashboard with load forecasting, cost and emissions insights, and an optional reinforcement-learning agent for shifting flexible electricity use.

## Features

- **FastAPI backend** for energy data, forecasts, cost estimates, and emissions.
- **Browser dashboard** built with HTML, CSS, JavaScript, and Chart.js.
- **Streamlit dashboard** as an alternative interface.
- **PPO energy-shifting environment** using Gymnasium and Stable-Baselines3.
- **Optional Groq chat** for questions about dashboard data.

## Project structure

```text
.
├── backend/
│   ├── main.py                 # FastAPI app and API endpoints
│   ├── database.py             # Database support
│   └── models/                 # Saved forecasting models
├── dataset/
│   ├── household_power_consumption.txt
│   ├── unified_energy_full.csv
│   └── convert_to_csv.py
├── frontend/                   # Static browser dashboard
├── tests/                      # Focused RL environment tests
├── streamlit_app.py            # Streamlit dashboard
├── requirements.txt            # Main app dependencies
├── requirements-rl.txt         # Optional RL dependencies
├── RL_ENVIRONMENT.md           # RL setup and usage details
├── Procfile                    # Web deployment command
└── smart-energy-forecasting-and-optimisation.ipynb
```

## Requirements

- Python 3.11
- The bundled dataset and model files are used by the forecasting features.
- Internet access is needed in the browser for the dashboard's Chart.js CDN.

## Setup on Windows

Run these commands from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Run the FastAPI backend and browser dashboard

Start the backend:

```powershell
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

The API is available at `http://127.0.0.1:8000`. Interactive API documentation is at `http://127.0.0.1:8000/docs`.

In a second terminal, serve the static frontend:

```powershell
cd frontend
python -m http.server 5500
```

Open `http://127.0.0.1:5500` in your browser. The frontend's API address is configured in [`frontend/app.js`](frontend/app.js) as `http://127.0.0.1:8000`. Change it when using a different backend host.

### Run the Streamlit dashboard instead

From the repository root:

```powershell
streamlit run streamlit_app.py
```

This dashboard calls the backend functions directly; it does not require a separate Uvicorn process.

## API overview

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Backend health message |
| `GET` | `/api/latest` | Most recent energy readings |
| `GET` | `/api/forecast` | Next 24-hour load forecast |
| `GET` | `/api/history` | Weekly usage trend |
| `GET` | `/api/cost` | Recent usage and time-of-use cost |
| `GET` | `/api/emission` | Recent estimated CO₂ emissions |
| `GET` | `/api/suggestion` | Energy-saving suggestion |
| `GET` | `/api/demand_forecast` | Demand and dispatch summary |
| `GET` | `/api/monthly_bill` | Monthly usage and cost summary |
| `POST` | `/api/rag_chat` | Ask a question about dashboard data |
| WebSocket | `/ws/updates` | Live dashboard alerts |

For chat, send JSON such as:

```json
{
  "query": "Why did my energy cost increase?",
  "lang": "en"
}
```

## Optional Groq chat

The chat endpoint requires a Groq API key. Set it in the same terminal before starting the backend or Streamlit:

```powershell
$env:GROQ_API_KEY = "your-api-key"
```

The rest of the application can run without this key; chat will be unavailable.

## Reinforcement-learning environment

The optional PPO environment shifts flexible load within a 24-hour episode while preserving the day's total energy. It uses the dashboard's time-of-use tariff and an illustrative carbon-intensity profile.

Install the additional dependencies:

```powershell
python -m pip install -r requirements-rl.txt
```

Train and evaluate the agent using the bundled dataset:

```powershell
python -m backend.rl_environment
```

The default run trains for 20,000 steps, saves the policy to `backend/models/energy_shift_ppo.zip`, and reports results for up to 30 complete days. For example:

```powershell
python -m backend.rl_environment --timesteps 50000 --evaluation-days 14
```

See [`RL_ENVIRONMENT.md`](RL_ENVIRONMENT.md) for additional details. The carbon profile is synthetic because the household dataset does not include grid-carbon measurements. Evaluation results are demonstrations on historical data, not a guarantee of future savings.

## Tests

Run the focused test suite from the repository root:

```powershell
python -m pytest -q tests
```

## Data and model notes

- The backend reads household readings from `dataset/household_power_consumption.txt` and aggregates them for the dashboard.
- Saved forecasting models are stored under `backend/models/`.
- The database uses SQLite.
- The API's demand forecast uses stored readings when available; behavior may be limited when the database has no readings.
- The dashboard's tariff and emissions values are estimates and should not be treated as utility billing or official carbon accounting.

## Deployment

The repository includes a [`Procfile`](Procfile) for starting the FastAPI app with Uvicorn and a [`runtime.txt`](runtime.txt) specifying Python 3.11. The static frontend must also be hosted and configured to call the deployed backend URL.
````
