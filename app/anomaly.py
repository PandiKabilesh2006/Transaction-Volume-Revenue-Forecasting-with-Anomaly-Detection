
import json
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"


class AnomalyDetector:
    def __init__(self):
        with open(ARTIFACT_DIR / "anomaly_config.json", "r") as file:
            self.config = json.load(file)

        self.threshold = self.config["modified_z_threshold"]
        self.target_config = self.config["targets"]

        for target, settings in self.target_config.items():
            if settings["mad"] <= 0:
                raise ValueError(f"Invalid MAD value for {target}.")

    def detect(self, target, actual, predicted):
        if target not in self.target_config:
            raise ValueError(f"Unsupported target: {target}")

        if not np.isfinite(actual) or not np.isfinite(predicted):
            raise ValueError("Actual and predicted values must be finite.")

        settings = self.target_config[target]

        residual = float(actual - predicted)
        median = settings["median_residual"]
        mad = settings["mad"]

        modified_z = (
            0.6745 * (residual - median) / mad
        )

        is_anomaly = abs(modified_z) > self.threshold

        return {
            "target": target,
            "actual": round(float(actual), 2),
            "predicted": round(float(predicted), 2),
            "residual": round(residual, 2),
            "modified_z_score": round(float(modified_z), 2),
            "is_anomaly": bool(is_anomaly),
            "threshold": self.threshold,
            "calibration_model": settings["model"]
        }
