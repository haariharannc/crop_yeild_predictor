from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "crop_yield_data.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "crop_yield_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
RANGES_PATH = MODEL_DIR / "feature_ranges.json"

TARGET = "crop_yield"
FEATURES = [
    "rainfall_mm",
    "soil_quality_index",
    "farm_size_hectares",
    "sunlight_hours",
    "fertilizer_kg",
]


def build_model() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )


def train_and_save() -> dict:
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    model = build_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "model_name": "Linear Regression",
        "rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "r2_score": round(float(r2_score(y_test, predictions)), 4),
        "mae": round(float(mean_absolute_error(y_test, predictions)), 2),
        "rmse": round(float(mean_squared_error(y_test, predictions, squared=False)), 2),
        "target_mean": round(float(y.mean()), 2),
        "target_min": round(float(y.min()), 2),
        "target_max": round(float(y.max()), 2),
    }

    feature_ranges = {
        column: {
            "min": float(df[column].min()),
            "max": float(df[column].max()),
            "mean": round(float(df[column].mean()), 2),
        }
        for column in FEATURES
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    RANGES_PATH.write_text(json.dumps(feature_ranges, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    saved_metrics = train_and_save()
    print(json.dumps(saved_metrics, indent=2))
