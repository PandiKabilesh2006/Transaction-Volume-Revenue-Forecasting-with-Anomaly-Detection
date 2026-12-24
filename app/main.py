
from fastapi import FastAPI, HTTPException, Query
from app.anomaly import AnomalyDetector
from app.forecasting import ForecastEngine
engine = ForecastEngine()
anomaly_detector = AnomalyDetector()

app = FastAPI(
    title="Transaction Volume and Revenue Forecasting API",
    description=(
        "Forecast daily transaction volume and revenue "
        "using trained XGBoost models."
    ),
    version="1.0.0"
)

# Load models once when the application starts
engine = ForecastEngine()


@app.get("/")
def home():
    return {
        "message": "Transaction Volume and Revenue Forecasting API",
        "status": "running",
        "documentation": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "models_loaded": True
    }


@app.get("/model-info")
def model_info():
    return {
        "project": engine.metadata["project"],
        "model_type": engine.metadata["model_type"],
        "targets": engine.metadata["targets"],
        "training_start": engine.metadata["training_start"],
        "training_end": engine.metadata["training_end"],
        "training_observations": engine.metadata["training_observations"],
        "forecasting_method": engine.metadata["forecasting_method"],
        "test_metrics": engine.metadata["test_metrics"]
    }


@app.get("/forecast")
def generate_forecast(
    horizon: int = Query(default=7, ge=1, le=30)
):
    try:
        predictions = engine.forecast(horizon=horizon)

        return {
            "forecast_horizon": horizon,
            "forecast": predictions
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

from typing import Literal

from pydantic import BaseModel, Field


class AnomalyRequest(BaseModel):
    target: Literal["TransactionVolume", "Revenue"]
    actual: float = Field(ge=0)
    predicted: float = Field(ge=0)


@app.post("/detect-anomaly")
def detect_anomaly(request: AnomalyRequest):
    try:
        result = anomaly_detector.detect(
            target=request.target,
            actual=request.actual,
            predicted=request.predicted
        )
        return result

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
