# SkyCast - U.S. Flight Delay Intelligence

[**Open the live SkyCast app**](https://skycast-h47g.onrender.com)

SkyCast explores U.S. flight delay history and estimates the chance that a
scheduled departure will be delayed by 15 minutes or more. It combines a
schedule-only prediction model with historical airport and airline analysis.

> Predictions are historical estimates, not live flight status or guarantees.
> Live weather and aircraft information are displayed for context only; they
> are not model inputs.

## Features

- Schedule-only departure-delay predictions for supported U.S. airports and
  airlines.
- Compare predicted risk across scheduled departure times.
- Batch prediction from a CSV.
- Historical delay summaries by airport, airline, route, hour, weekday, and
  month.
- Interactive airport map, observed airline rankings, and model report.
- Optional account sign-in and saved searches.

## Pages

| Route | Description |
| --- | --- |
| `/` | Network overview and monthly history |
| `/predict` | Single-flight prediction and historical comparison |
| `/airports` | Airport map, airport history, and airline comparison |
| `/trends` | Historical delay patterns by schedule |
| `/model` | Model evaluation, feature importance, and limitations |

## Quick start

Requires Python 3.9 or newer; Python 3.11 is recommended.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>. You can also run the environment's Python
directly without activating it: `.venv\Scripts\python.exe app.py` on Windows.

Leaflet and Chart.js are loaded by the browser from public CDNs; no Node.js
packages are required.

## Model

The target is a departure delay of at least 15 minutes. Cancelled flights and
rows with invalid schedule or delay values are excluded. Model inputs are:

- Airline, origin, and destination
- Scheduled departure hour and minute
- Weekday and month
- Great-circle airport distance in miles

Weather is not used for prediction, class weighting is not used, and Spirit
(NK) is not offered as a prediction option.

### Time-based evaluation

The model uses BTS records from November 2025 through October 2026:

| Split | Period | Use |
| --- | --- | --- |
| Training | Nov 2025-Jun 2026 | Fit candidate models |
| Validation | Jul-Aug 2026 | Select model and thresholds |
| Holdout test | Sep-Oct 2026 | Final evaluation; not used for selection |

Candidate fitting samples up to 100,000 eligible flights per month (seed 42).
The historical-average benchmark uses training-period data only. The selected
model is refit on a 100,000-flight sample from each of the 12 months. All
eligible validation and holdout records are used for evaluation.

The chosen model is `HistGradientBoostingClassifier`, selected for the lowest
validation Brier score among the classifiers. The table below reports the
saved validation and holdout results; precision, recall, and F1 are percentages.

| Candidate | Validation AUC | Validation Brier | Validation precision | Validation recall | Validation F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical average | 0.705202 | 0.187563 | 38.93% | 74.97% | 51.25% |
| Logistic regression | 0.698951 | 0.186035 | 40.41% | 70.48% | 51.37% |
| Gradient boosting | **0.718028** | **0.178618** | 40.90% | 73.08% | **52.45%** |

| Candidate | Holdout AUC | Holdout Brier | Holdout precision | Holdout recall | Holdout F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical average | 0.683576 | 0.160628 | 29.80% | 75.43% | 42.72% |
| Logistic regression | 0.686830 | 0.159805 | 31.49% | 72.20% | 43.86% |
| Gradient boosting | **0.706763** | **0.156627** | **36.40%** | 59.51% | **45.17%** |

The final holdout contains 1,185,454 eligible flights. The selected model's
binary decision cutoff is **22.2078%**. Risk labels use validation-derived
probability boundaries:

| Risk | Predicted probability | Validation-observed delay rate |
| --- | --- | ---: |
| Low | < 16.7937% | 11.98% |
| Medium | 16.7937% to < 31.1342% | 27.34% |
| High | >= 31.1342% | 47.65% |

The full [model report](model/report.json) includes candidate thresholds,
sample counts, feature importance, and predicted-versus-observed rates by
probability decile for validation and holdout data.

## Historical data

Historical summaries use BTS monthly exports in
`flight_delay_dataset/bts_recent/` (November 2025-October 2026). The summary
cache is `model/flight_summaries.json.gz`; the app can load this prebuilt cache
when the source CSVs are absent. Raw CSVs are needed to rebuild the cache or
retrain the model, but not to serve the prebuilt summaries and model.

To rebuild the summary cache after supplying the monthly files:

```bash
python flight_summaries.py
```

To import a range of official BTS monthly exports:

```bash
python import_bts_recent.py 2025-11 2026-10
```

Source: [BTS On-Time Performance](https://www.transtats.bts.gov/ONTIME/).
Importing data does not retrain the deployed model.

The old 2019 CSV files are not included. They used incompatible carrier codes
and are not mixed into the summaries or current model.

## API examples

```text
GET /api/summary/overview
GET /api/summary/airport/ATL
GET /api/summary/airlines
GET /api/summary/trends?airport=ATL&airline=DL
GET /api/historical-rate?origin=ATL&destination=LAX&airline=DL&hour=8
```

Batch prediction accepts a CSV with these columns:

```text
carrier_code,origin_airport,destination_airport,scheduled_departure_dt
```

## Configuration and Google sign-in

The app reads configuration from environment variables; it does not
automatically load a `.env` file. Do not commit secrets.

| Variable | Purpose |
| --- | --- |
| `SKYCAST_SECRET_KEY` | Required outside local development |
| `SKYCAST_DB_PATH` | Optional SQLite database path |
| `GOOGLE_CLIENT_ID` | Optional Google OAuth web client ID |
| `GOOGLE_CLIENT_SECRET` | Optional Google OAuth web client secret |
| `GOOGLE_REDIRECT_URI` | OAuth callback, e.g. `http://localhost:5000/auth/google/callback` |

Google sign-in uses the `openid email profile` scopes. Configure the callback
URL exactly in the Google Cloud OAuth client. For local PowerShell testing:

```powershell
$env:GOOGLE_CLIENT_ID = "your-client-id"
$env:GOOGLE_CLIENT_SECRET = "your-client-secret"
$env:GOOGLE_REDIRECT_URI = "http://localhost:5000/auth/google/callback"
python app.py
```

Set production values in your hosting provider's environment/secret settings.
The app fails at startup if `SKYCAST_SECRET_KEY` is missing outside local
development. Guest searches are stored in browser local storage; signed-in
searches are stored in SQLite.

GitHub stores the source code but does not run this Flask application. Deploy
it to a Python-capable host; GitHub Pages alone cannot serve the backend.
Configure secrets in the host's runtime settings. GitHub Actions secrets are
not automatically passed to a deployed app.

## Tests and model training

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

Retrain the model after supplying all 12 compressed monthly BTS files:

```bash
python train_us_model.py
```

The script updates `model/model.joblib` and `model/report.json`; restart the
server after training. The prebuilt summary cache allows the app to run
without the source CSVs.

## Live services and attribution

- [Open-Meteo](https://open-meteo.com/) provides weather context.
- [OpenSky Network](https://opensky-network.org/) provides aircraft context.
- Airport coordinates and identifiers are based on
  [OurAirports](https://github.com/davidmegginson/ourairports-data).
- The map uses Esri basemap tiles and labels. Attribution is displayed in the
  app for Esri, HERE, Garmin, OpenStreetMap contributors, and the GIS user
  community.
- [Leaflet](https://leafletjs.com/) and
  [Chart.js](https://www.chartjs.org/) are browser-side libraries.

These external services may have availability or rate limits. The current
weather and traffic integrations do not require API keys.

## License

No license file is currently included. Add a license before granting others
permission to reuse or distribute this project.
