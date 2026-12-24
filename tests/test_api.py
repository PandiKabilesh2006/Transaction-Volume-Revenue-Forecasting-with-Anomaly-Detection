
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["models_loaded"] is True


def test_model_info():
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["model_type"] == "XGBoost"
    assert "TransactionVolume" in data["targets"]
    assert "Revenue" in data["targets"]


def test_forecast():
    response = client.get("/forecast?horizon=7")
    assert response.status_code == 200

    data = response.json()
    assert data["forecast_horizon"] == 7
    assert len(data["forecast"]) == 7

    for prediction in data["forecast"]:
        assert prediction["transaction_volume"] >= 0
        assert prediction["revenue"] >= 0


def test_invalid_forecast_horizon():
    response = client.get("/forecast?horizon=31")
    assert response.status_code == 422


def test_revenue_anomaly():
    response = client.post(
        "/detect-anomaly",
        json={
            "target": "Revenue",
            "actual": 200918.98,
            "predicted": 52855.71
        }
    )

    assert response.status_code == 200
    assert response.json()["is_anomaly"] is True


def test_normal_revenue():
    response = client.post(
        "/detect-anomaly",
        json={
            "target": "Revenue",
            "actual": 60000,
            "predicted": 58000
        }
    )

    assert response.status_code == 200
    assert response.json()["is_anomaly"] is False


def test_transaction_volume():
    response = client.post(
        "/detect-anomaly",
        json={
            "target": "TransactionVolume",
            "actual": 80,
            "predicted": 80
        }
    )

    assert response.status_code == 200
    assert response.json()["is_anomaly"] is False
    assert response.json()["calibration_model"] == "SARIMA"
