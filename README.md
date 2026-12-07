# AutoPrice Predictor

A used car resale price prediction web application for the Indian automotive market, powered by a scikit-learn ensemble regression model and deployed as a static frontend with a Python serverless inference API on Vercel.

Live deployment: https://autoprice-predictor.vercel.app

---

## Overview

AutoPrice Predictor estimates the fair resale value (in Indian Rupees, `₹`) of a used car from 11 vehicle specifications and 4 engineered domain features. Alongside the point estimate, the API can compute depreciation curves across model years and odometer readings, and the frontend visualizes historical brand pricing trends from the training dataset.

### Key Features

- **Ensemble ML Valuation:** Combines `HistGradientBoostingRegressor`, `GradientBoostingRegressor`, and `RandomForestRegressor` inside a `TransformedTargetRegressor` (`log1p` / `expm1`) for accurate, strictly non-negative price predictions.
- **Indian Currency Formatting:** Outputs exact INR formatting with Indian digit grouping (e.g., `₹ 11,55,622`) and compact Lakh/Crore labels (e.g., `₹ 11.56 Lakh`).
- **Interactive Valuation Curves:** Evaluates depreciation trajectories across model years and `km_driven` ranges on demand (`include_curves: true`).
- **Brand Defaults & Market Insights:** Pre-populated brand-specific medians/modes and year-by-year market stats served from `public/metadata.json`.
- **Responsive UI:** Single-page interface (`public/index.html`) with automatic and manual light/dark theme support.

---

## Model & Dataset

- **Dataset:** `Cardetails.csv` — **6,717** cleaned used-car records across **31** brands spanning model years **1994–2020** (after dropping nulls, duplicates, and the `torque` column, and imputing zero/missing mileage values).
- **Train / Test Split:** 80% training / 20% testing (`random_state=42`).
- **Voting Ensemble Weights:**
  - `HistGradientBoostingRegressor` (`weight = 0.45`, `max_iter=300`, `learning_rate=0.07`, `l2_regularization=1.0`, `min_samples_leaf=15`, native categorical handling)
  - `GradientBoostingRegressor` (`weight = 0.35`, `n_estimators=300`, `learning_rate=0.07`, `max_depth=6`, `min_samples_leaf=10`)
  - `RandomForestRegressor` (`weight = 0.20`, `n_estimators=60`, `max_depth=16`, `min_samples_leaf=2`, `max_features=0.8`)

### Recorded Evaluation Metrics (`public/metadata.json`)

| Metric | Value |
| --- | --- |
| **$R^2$ Score** | `0.9415` (`94.1%`) |
| **Mean Absolute Error (MAE)** | `₹ 68,223` |
| **Mean Absolute Percentage Error (MAPE)** | `15.91%` |

### Input & Engineered Features

**11 Raw Input Features:**
1. `name` — Brand name (31 supported brands, e.g., `Maruti`, `Hyundai`, `Honda`, `BMW`, `Mercedes-Benz`)
2. `year` — Manufacturing year (`1994`–`2020` in dataset)
3. `km_driven` — Total kilometers driven
4. `fuel` — `Diesel`, `Petrol`, `LPG`, or `CNG`
5. `seller_type` — `Individual`, `Dealer`, or `Trustmark Dealer`
6. `transmission` — `Manual` or `Automatic`
7. `owner` — `First Owner`, `Second Owner`, `Third Owner`, `Fourth & Above Owner`, or `Test Drive Car`
8. `mileage` — Fuel efficiency (kmpl / km/kg)
9. `engine` — Engine displacement (CC)
10. `max_power` — Maximum power (bhp)
11. `seats` — Number of seats

**4 Derived Features (`preprocess.py` / `api/predict.py`):**
- `car_age` = `max(2024 - year, 0.0)`
- `km_per_year` = `km_driven / (car_age + 0.5)`
- `power_to_engine` = `max_power / max(engine, 100.0)`
- `is_luxury` = `1.0` if brand is in `{Audi, BMW, Jaguar, Land, Lexus, Mercedes-Benz, Volvo}`, else `0.0`

---

## Tech Stack & Requirements

- **Python:** `>=3.12` (`.python-version` specifies `3.12`)
- **Runtime Dependencies (`pyproject.toml`):**
  - `scikit-learn==1.7.0`
  - `numpy>=1.26.4`
  - `joblib>=1.4.2`
- **Training & Preprocessing Dependencies (`requirements.txt`):**
  - All runtime dependencies above plus `pandas>=2.0.0`
- **Frontend:** Vanilla HTML, CSS, and JavaScript (`public/index.html`)
- **Deployment Platform:** Vercel (Static assets in `public/` + Python Serverless Function in `api/predict.py`)

> **Important:** `model.joblib` was serialized with `scikit-learn==1.7.0`. Keep `scikit-learn==1.7.0` pinned when serving the pre-trained model artifact, or retrain via `train_model.py` if upgrading scikit-learn.

---

## Project Structure

```text
AutoPrice Predictor/
├── api/
│   ├── predict.py          # Vercel Python serverless handler (POST /api/predict)
│   ├── preprocess.py       # Shared preprocessing helpers
│   └── model.joblib        # Trained compressed ensemble model (loaded by predict.py)
├── public/
│   ├── index.html          # Single-page web UI
│   └── metadata.json       # Model metrics, brand options, defaults, and market stats
├── Cardetails.csv          # Raw used-car listings dataset
├── carpp.ipynb             # Exploratory / model development notebook
├── preprocess.py           # Preprocessing pipeline used by train_model.py
├── train_model.py          # Training script, evaluation, and artifact exporter
├── model.joblib            # Root copy of trained compressed ensemble model
├── pyproject.toml          # Project metadata & Vercel Python entrypoint config
├── requirements.txt        # Python dependencies for pip / Vercel build
├── uv.lock                 # Locked dependency graph for uv
├── vercel.json             # Vercel serverless function configuration (maxDuration: 30s)
├── .python-version         # Python 3.12 pin
├── .vercelignore           # Files excluded from Vercel deployments (.venv, __pycache__)
└── .gitignore              # Git ignore rules (.venv, .vercel, .env*, caches)
```

---

## Local Setup & Usage

### 1. Clone the repository

```bash
git clone https://github.com/SriramYella/autoprice-predictor.git
cd autoprice-predictor
```

### 2. Install Python dependencies

Using **uv** (recommended):

```bash
uv sync
```

Or using **pip** with a virtual environment:

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Train the model (optional)

Pre-trained `model.joblib` and `public/metadata.json` are already included. To retrain from `Cardetails.csv`:

```bash
python train_model.py
```

This trains the ensemble, prints evaluation metrics (including Budget, Mid-range, and Luxury tier MAE/MAPE), writes `model.joblib` at the repo root, and updates `public/metadata.json`. If you retrain, copy the updated `model.joblib` into `api/model.joblib` as well so the serverless function uses the latest weights:

```bash
# Windows (PowerShell):
Copy-Item model.joblib api/model.joblib -Force
# macOS / Linux:
# cp model.joblib api/model.joblib
```

To regenerate `public/metadata.json` without retraining:

```bash
python train_model.py --metadata-only
```

### 4. Run locally with Vercel CLI

```bash
npm i -g vercel
vercel dev
```

---

## API Reference

### `POST /api/predict`

Predicts the resale price for a single vehicle configuration and optionally returns year/odometer depreciation curves.

**Request Body (`application/json`):**

```json
{
  "name": "Hyundai",
  "year": 2018,
  "km_driven": 45000,
  "fuel": "Diesel",
  "seller_type": "Dealer",
  "transmission": "Manual",
  "owner": "First Owner",
  "mileage": 19.6,
  "engine": 1582,
  "max_power": 126,
  "seats": 5,
  "include_curves": true
}
```

**Response (`200 OK`):**

```json
{
  "price": 850000,
  "price_formatted": "₹ 8,50,000",
  "price_compact": "₹ 8.50 Lakh",
  "curves": {
    "year": [[2008, 250000], ...],
    "km_driven": [[1000, 920000], ...]
  }
}
```

*(Numerical values in the response example are illustrative; `curves` is included only when `include_curves` is truthy.)*

---

## Deployment on Vercel

The repository is pre-configured for zero-config Vercel deployment:

- **`vercel.json`:** Sets `maxDuration: 30` seconds for `api/predict.py`.
- **`pyproject.toml`:** Defines `[tool.vercel] entrypoint = "api.predict:handler"`.
- **`.python-version`:** Pins Python `3.12`.
- **`.vercelignore`:** Excludes `.venv` and `__pycache__` from deployment bundles.

Once connected to a GitHub repository in the Vercel dashboard (Project Settings → Git), every push to the production branch automatically triggers a new Vercel production build and deployment, and pull requests receive preview deployments.
