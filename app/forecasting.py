
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

TARGETS = ["TransactionVolume", "Revenue"]


class ForecastEngine:

    def __init__(self):

        # Load model metadata
        with open(ARTIFACT_DIR / "metadata.json", "r") as file:
            self.metadata = json.load(file)

        self.feature_columns = self.metadata["feature_columns"]

        # Load transaction volume model
        self.volume_model = XGBRegressor()
        self.volume_model.load_model(
            ARTIFACT_DIR / "transactionvolume_model.json"
        )

        # Load revenue model
        self.revenue_model = XGBRegressor()
        self.revenue_model.load_model(
            ARTIFACT_DIR / "revenue_model.json"
        )

        # Load historical daily data
        self.history = pd.read_csv(
            ARTIFACT_DIR / "historical_data.csv",
            index_col=0,
            parse_dates=True
        )
        self.history[TARGETS] = self.history[TARGETS].astype(float)

        self.history.index = pd.DatetimeIndex(self.history.index)

        # Validate historical data
        if self.history[TARGETS].isna().any().any():
            raise ValueError("Historical data contains missing values.")

        if len(self.history) < 28:
            raise ValueError("At least 28 historical days are required.")

    def create_features(self, history, forecast_date):

        features = {}

        for target in TARGETS:

            values = history[target]

            features[f"{target}_lag_1"] = values.iloc[-1]
            features[f"{target}_lag_7"] = values.iloc[-7]
            features[f"{target}_lag_14"] = values.iloc[-14]
            features[f"{target}_lag_28"] = values.iloc[-28]

            features[f"{target}_rolling_mean_7"] = (
                values.iloc[-7:].mean()
            )

            features[f"{target}_rolling_mean_14"] = (
                values.iloc[-14:].mean()
            )

        features["DayOfWeek"] = forecast_date.day_of_week
        features["Month"] = forecast_date.month
        features["DayOfMonth"] = forecast_date.day
        features["IsWeekend"] = int(forecast_date.day_of_week >= 5)

        feature_frame = pd.DataFrame(
            [features],
            index=[forecast_date]
        )

        # Preserve the exact training feature order
        feature_frame = feature_frame[self.feature_columns]

        return feature_frame

    def forecast(self, horizon=30):

        if not isinstance(horizon, int) or isinstance(horizon, bool):
            raise ValueError("Horizon must be an integer.")

        if not 1 <= horizon <= 30:
            raise ValueError("Horizon must be between 1 and 30 days.")

        # Work on a copy so repeated API requests do not
        # modify the original historical data.
        history = self.history.copy()

        forecast_results = []

        for _ in range(horizon):

            forecast_date = (
                history.index[-1] + pd.Timedelta(days=1)
            )

            X_next = self.create_features(
                history,
                forecast_date
            )

            # Predict both targets
            volume = max(
                0.0,
                float(self.volume_model.predict(X_next)[0])
            )

            revenue = max(
                0.0,
                float(self.revenue_model.predict(X_next)[0])
            )

            # Store predictions
            forecast_results.append({
                "date": forecast_date.strftime("%Y-%m-%d"),
                "transaction_volume": round(volume, 2),
                "revenue": round(revenue, 2)
            })

            # Update both target histories recursively
            history.loc[forecast_date, TARGETS] = [
                volume,
                revenue
            ]

        return forecast_results
