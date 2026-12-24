# Transaction Volume & Revenue Forecasting with Anomaly Detection

A time-series machine learning project that forecasts daily transaction volume and revenue using XGBoost and detects unusual business activity using validation-calibrated Median Absolute Deviation (MAD).

The project includes an end-to-end pipeline covering data preprocessing, exploratory analysis, forecasting, anomaly detection, REST API development, and an interactive Streamlit dashboard.

## 1. Project Overview

The objective is to build a forecasting and anomaly detection system that can:

- Forecast daily transaction volume and revenue.
- Identify weekly seasonality and historical business patterns.
- Compare statistical and machine learning forecasting models.
- Evaluate models using chronological validation and rolling-origin cross-validation.
- Detect unusual deviations between actual and expected business activity.
- Expose forecasting and anomaly detection functionality through a REST API.
- Visualize historical trends, forecasts, and anomaly results through an interactive dashboard.

**Dataset note:** This project uses UCI Online Retail II, a retail transaction dataset. It is not PayPal payment data. The dataset serves as a proxy for studying transaction-volume and revenue patterns.

## 2. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Statistical Forecasting | Statsmodels |
| API Development | FastAPI, Uvicorn |
| Dashboard | Streamlit |
| Testing | Pytest, HTTPX |
| Data Visualization | Streamlit charts |

## 3. Dataset

**Dataset:** UCI Online Retail II

The dataset contains online retail transactions recorded between December 2009 and December 2011.

Original dataset characteristics:

- 1,067,371 transaction records.
- 8 original columns.
- 43 countries.
- 5,305 unique stock codes.
- 53,628 unique invoices.

### Target Variables

Two daily time-series targets were constructed:

**Transaction Volume**
- Number of distinct regular invoices containing at least one positive-quantity transaction line.

**Revenue**
- Sum of quantity multiplied by unit price for eligible positive-quantity, positive-price sales records.

### Data Processing Decisions

The preprocessing pipeline addressed several data-quality issues:

- Removed 34,335 exact duplicate records.
- Excluded cancellation transactions from valid transaction volume.
- Excluded negative-quantity adjustments from gross sales revenue.
- Excluded negative-price bad-debt accounting adjustments from gross sales revenue.
- Preserved zero-price records because they contribute zero revenue.
- Retained special stock codes rather than assuming all nonnumeric codes were invalid.
- Investigated an unusually large transaction quantity and retained it rather than deleting an observation without sufficient evidence.

The final daily dataset contains **739 consecutive daily observations**, from December 1, 2009, to December 9, 2011.

## 4. Exploratory Data Analysis

The exploratory analysis investigated:

- Transaction volume and revenue distributions.
- Missing values and duplicate records.
- Cancellation and adjustment patterns.
- Daily business activity.
- Weekly seasonality.
- Revenue fluctuations and unusual observations.
- Time-series trends and residual behavior.

STL decomposition with a weekly seasonal period of seven revealed strong weekly patterns.

The daily dataset includes zero-activity days, which were retained rather than removed.

## 5. Forecasting Methodology

### Chronological Data Splitting

A time-aware split was used to prevent future information from leaking into model training.

| Dataset | Period | Observations |
|---|---|---:|
| Training | Dec 1, 2009 – Oct 10, 2011 | 679 |
| Validation | Oct 11, 2011 – Nov 9, 2011 | 30 |
| Test | Nov 10, 2011 – Dec 9, 2011 | 30 |

### Models Evaluated

The following forecasting approaches were compared:

- Naive Forecast
- Seasonal Naive Forecast
- Weekday Mean Baseline
- Holt-Winters Exponential Smoothing
- SARIMA
- XGBoost

### XGBoost Feature Engineering

The XGBoost models used:

**Lag Features**
- Lag 1
- Lag 7
- Lag 14
- Lag 28

**Rolling Features**
- Rolling mean over 7 days.
- Rolling mean over 14 days.

**Calendar Features**
- Day of week.
- Month.
- Day of month.
- Weekend indicator.

### Recursive Forecasting

For multi-step forecasting, predictions were generated recursively.

Previously predicted values were used to construct future lag and rolling features rather than using actual future observations.

Separate XGBoost configurations were selected for transaction volume and revenue.

### Rolling-Origin Cross-Validation

Four expanding-window validation folds were used, each with a 30-day forecasting horizon.

Average fold WAPE:

| Model | Transaction Volume | Revenue |
|---|---:|---:|
| XGBoost | 20.74% | 34.57% |
| SARIMA | 22.66% | 41.30% |
| Seasonal Naive | 22.71% | 39.21% |

XGBoost achieved the best average WAPE for both targets in rolling-origin validation.

## 6. Final Model Selection

| Forecast Target | Selected Model |
|---|---|
| Transaction Volume | Regularized XGBoost |
| Revenue | XGBoost |

Separate configurations were selected because the two targets exhibited different forecasting behavior.

## 7. Final Test Results

The selected models were evaluated on the untouched chronological test period.

| Target | Model | MAE | RMSE | WAPE |
|---|---|---:|---:|---:|
| Transaction Volume | XGBoost | 14.37 | 18.56 | 14.80% |
| Transaction Volume | Seasonal Naive | 18.20 | 23.07 | 18.74% |
| Revenue | XGBoost | 14,274.22 | 31,458.35 | 25.35% |
| Revenue | Seasonal Naive | 14,500.51 | 28,689.49 | 25.75% |

### Key Findings

- Transaction volume improved by 3.95 percentage points in WAPE compared with the Seasonal Naive baseline.
- Revenue improved by 0.40 percentage points in WAPE.
- Revenue RMSE remained higher than the baseline, indicating occasional larger forecast errors.

These results demonstrate stronger forecasting performance for transaction volume, while revenue forecasting remains more challenging due to large fluctuations and extreme observations.

## 8. Anomaly Detection

Anomaly detection uses the Modified Z-score based on Median Absolute Deviation (MAD).

For residual \(r_i\):

\[
M_i =
\frac{0.6745(r_i-\operatorname{median}(r))}
{MAD}
\]

An observation is flagged when:

\[
|M_i| > 3.5
\]

### Calibration

The anomaly thresholds were calibrated using validation-period residuals.

| Target | Calibration Model | Median Residual | MAD |
|---|---|---:|---:|
| Transaction Volume | SARIMA | -2.934905 | 11.573804 |
| Revenue | XGBoost | -2244.971816 | 9074.789434 |

### Test-Period Findings

- Two revenue anomalies were identified.
- Zero transaction-volume anomalies were identified.

The unusual observations represent statistical deviations from expected business activity.

**Important:** This system performs business activity anomaly detection, not payment fraud detection. An anomaly does not establish fraudulent behavior.

## 9. Production Model Artifacts

The trained forecasting models and supporting configuration files are stored in the `artifacts/` directory.

| Artifact | Description |
|---|---|
| `transactionvolume_model.json` | Trained transaction-volume XGBoost model |
| `revenue_model.json` | Trained revenue XGBoost model |
| `metadata.json` | Model metadata and evaluation metrics |
| `historical_data.csv` | Historical daily time-series data |
| `anomaly_config.json` | MAD calibration parameters |

The models were reloaded and their predictions were verified against the original in-memory models.

## 10. Interactive Streamlit Dashboard

The project includes an interactive Streamlit dashboard connected to the FastAPI backend.

### Dashboard Pages

**Overview**
- Historical transaction volume.
- Historical revenue.
- Total transactions and revenue.
- Average daily activity.
- Final model evaluation metrics.

**Forecasting**
- Select a forecast horizon from 1 to 30 days.
- Generate transaction-volume and revenue predictions.
- View forecast charts.
- Inspect detailed forecast values.
- Download forecasts as CSV.

**Anomaly Detection**
- Select transaction volume or revenue.
- Enter actual and predicted values.
- Calculate residuals and Modified Z-scores.
- Display anomaly classification.

**Model Information**
- View training period and observation count.
- View selected forecasting models.
- Inspect test evaluation metrics.
- Review anomaly detection calibration parameters.
- Understand model limitations.

## 11. FastAPI Deployment

The forecasting and anomaly detection functionality is exposed through FastAPI.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API status |
| GET | `/health` | Health check |
| GET | `/model-info` | Model metadata and evaluation metrics |
| GET | `/forecast?horizon=7` | Generate future forecasts |
| POST | `/detect-anomaly` | Detect unusual observations |

Forecast horizons between 1 and 30 days are supported.

### Example Forecast Request

```text
GET /forecast?horizon=7
```

### Example Anomaly Request

```json
{
  "target": "Revenue",
  "actual": 200918.98,
  "predicted": 52855.71
}
```

The API returns:
- Actual and predicted values.
- Residual.
- Modified Z-score.
- Anomaly classification.
- Detection threshold.
- Calibration model.

Interactive API documentation is available through `/docs`.

## 12. Local Setup and Installation

### Prerequisites

- Python 3.10 or later.
- Git.
- pip.

### Clone the Repository

```bash
git clone <your-repository-url>
cd <your-project-folder>
```

### Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Start the FastAPI Backend

Open the first terminal:

```bash
python -m uvicorn app.main:app --reload
```

API address:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### Start the Streamlit Dashboard

Open a second terminal, activate the virtual environment, and run:

```bash
python -m streamlit run dashboard.py
```

Dashboard address:

```text
http://localhost:8501
```

Both FastAPI and Streamlit must be running for the dashboard to function.

## 13. Automated Testing

The API is tested using Pytest and FastAPI's test client.

Run:

```bash
python -m pytest tests/test_api.py -v
```

The current test suite contains eight passing tests covering:

- Homepage.
- Health endpoint.
- Model information.
- Forecast generation.
- Invalid forecast horizon.
- Revenue anomaly detection.
- Normal revenue classification.
- Normal transaction-volume classification.

Latest recorded result: **8 passed**.

## 14. Project Structure

```text
Transaction Volume Revenue Forecasting/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── forecasting.py
│   └── anomaly.py
│
├── artifacts/
│   ├── historical_data.csv
│   ├── metadata.json
│   ├── revenue_model.json
│   ├── transactionvolume_model.json
│   └── anomaly_config.json
│
├── tests/
│   └── test_api.py
│
├── dashboard.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 15. Limitations and Future Improvements

### Current Limitations

- The dataset represents online retail transactions rather than real payment-platform transactions.
- Historical patterns may not generalize to other businesses or payment systems.
- Recursive forecasts can accumulate prediction errors over longer horizons.
- Revenue predictions are sensitive to unusually large transactions.
- MAD calibration is based on a limited validation period.
- The current anomaly API accepts actual and predicted values from the caller; it is not yet connected to a live transaction monitoring pipeline.
- Statistical anomalies are not confirmed fraud.

### Future Improvements

- Integrate live transaction data and automated forecast monitoring.
- Develop a continuous actual-versus-predicted monitoring pipeline.
- Improve anomaly calibration using larger rolling validation windows.
- Implement automated model retraining.
- Evaluate additional forecasting architectures.
- Add cloud deployment, logging, and production monitoring.

## 16. Author

**Pandi Kabilesh P**

B.Tech – Artificial Intelligence and Data Science

Shiv Nadar University Chennai

---

**Project:** Transaction Volume & Revenue Forecasting with Anomaly Detection

**Focus Areas:** Time-Series Forecasting, Machine Learning, Anomaly Detection, Model Evaluation, FastAPI, Streamlit