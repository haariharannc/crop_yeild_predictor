from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

from train_model import FEATURES, METRICS_PATH, MODEL_PATH, RANGES_PATH, TARGET, train_and_save


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "crop_yield_data.csv"

app = Flask(__name__)


DISPLAY_NAMES = {
    "rainfall_mm": "Rainfall (mm)",
    "soil_quality_index": "Soil Quality Index",
    "farm_size_hectares": "Farm Size (hectares)",
    "sunlight_hours": "Sunlight Hours",
    "fertilizer_kg": "Fertilizer (kg)",
}


SUGGESTION_UNITS = {
    "rainfall_mm": "mm",
    "soil_quality_index": "index points",
    "farm_size_hectares": "hectares",
    "sunlight_hours": "hours",
    "fertilizer_kg": "kg",
}


def ensure_artifacts() -> None:
    if not MODEL_PATH.exists() or not METRICS_PATH.exists() or not RANGES_PATH.exists():
        train_and_save()


def load_artifacts():
    ensure_artifacts()
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    ranges = json.loads(RANGES_PATH.read_text(encoding="utf-8"))
    return model, metrics, ranges


def parse_float(name: str, default: float) -> float:
    value = request.args.get(name, "").strip()
    if value == "":
        return float(default)
    try:
        return float(value)
    except ValueError:
        return float(default)


def build_filters(ranges: dict) -> dict:
    filters = {}
    for feature in FEATURES:
        minimum = ranges[feature]["min"]
        maximum = ranges[feature]["max"]
        low = parse_float(f"{feature}_min", minimum)
        high = parse_float(f"{feature}_max", maximum)
        if low > high:
            low, high = high, low
        filters[feature] = {"min": low, "max": high}
    return filters


def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    filtered = df.copy()
    for feature, bounds in filters.items():
        filtered = filtered[
            filtered[feature].between(bounds["min"], bounds["max"], inclusive="both")
        ]
    return filtered


def build_prediction_input(ranges: dict) -> dict:
    values = {}
    for feature in FEATURES:
        default = ranges[feature]["mean"]
        values[feature] = parse_float(feature, default)
    return values


def percent(value: float, low: float, high: float) -> float:
    if high == low:
        return 0.0
    return max(0.0, min(100.0, ((value - low) / (high - low)) * 100))


def make_histogram(values: pd.Series, bins: int = 12) -> list[dict]:
    if values.empty:
        return [{"height": 0, "label": ""} for _ in range(bins)]
    counts = pd.cut(values, bins=bins).value_counts(sort=False)
    max_count = int(counts.max()) or 1
    bars = []
    for interval, count in counts.items():
        bars.append(
            {
                "height": round((int(count) / max_count) * 100, 1),
                "label": f"{interval.left:.0f}-{interval.right:.0f}",
            }
        )
    return bars


def make_feature_distribution(df: pd.DataFrame) -> list[dict]:
    charts = []
    for feature in FEATURES:
        counts = pd.cut(df[feature], bins=8).value_counts(sort=False)
        max_count = int(counts.max()) or 1
        charts.append(
            {
                "name": DISPLAY_NAMES[feature],
                "bars": [
                    {
                        "height": round((int(count) / max_count) * 100, 1),
                        "label": f"{interval.left:.0f}-{interval.right:.0f}",
                    }
                    for interval, count in counts.items()
                ],
            }
        )
    return charts


def make_correlation_chart(df: pd.DataFrame) -> list[dict]:
    correlations = df.corr(numeric_only=True)[TARGET].drop(TARGET).sort_values()
    return [
        {
            "name": DISPLAY_NAMES[feature],
            "value": round(float(value), 3),
            "width": round(abs(float(value)) * 100, 1),
            "direction": "positive" if value >= 0 else "negative",
        }
        for feature, value in correlations.items()
    ]


def make_scatter_points(df: pd.DataFrame, feature: str, limit: int = 140) -> list[dict]:
    if df.empty:
        return []
    sampled = df.sample(n=min(limit, len(df)), random_state=42)
    x_min = float(df[feature].min())
    x_max = float(df[feature].max())
    y_min = float(df[TARGET].min())
    y_max = float(df[TARGET].max())
    return [
        {
            "x": percent(row[feature], x_min, x_max),
            "y": 100 - percent(row[TARGET], y_min, y_max),
            "yield": round(float(row[TARGET]), 2),
            "feature": round(float(row[feature]), 2),
        }
        for _, row in sampled.iterrows()
    ]


def make_suggestions(
    df: pd.DataFrame,
    prediction_input: dict,
    predicted_yield: float,
    metrics: dict,
) -> dict:
    high_yield_cutoff = df[TARGET].quantile(0.75)
    high_yield_df = df[df[TARGET] >= high_yield_cutoff]
    high_profile = high_yield_df[FEATURES].median()
    current = pd.Series(prediction_input)

    gaps = (high_profile - current).abs().sort_values(ascending=False)
    recommendations = []
    for feature in gaps.index[:3]:
        difference = float(high_profile[feature] - current[feature])
        if abs(difference) < 0.01:
            action = "Keep"
            detail = "already close to the high-yield median"
        elif difference > 0:
            action = "Increase"
            detail = f"toward {high_profile[feature]:.2f} {SUGGESTION_UNITS[feature]}"
        else:
            action = "Reduce"
            detail = f"toward {high_profile[feature]:.2f} {SUGGESTION_UNITS[feature]}"
        recommendations.append(
            {
                "feature": DISPLAY_NAMES[feature],
                "action": action,
                "detail": detail,
                "difference": round(abs(difference), 2),
            }
        )

    if predicted_yield >= metrics["target_mean"]:
        summary = "This setup is above the dataset average. Focus on fine tuning the largest gaps."
        status = "Strong"
    else:
        summary = "This setup is below the dataset average. The suggestions below show where high-yield farms differ most."
        status = "Needs improvement"

    return {
        "status": status,
        "summary": summary,
        "high_yield_cutoff": round(float(high_yield_cutoff), 2),
        "recommendations": recommendations,
    }


@app.route("/")
def index():
    model, metrics, ranges = load_artifacts()
    df = pd.read_csv(DATA_PATH)

    filters = build_filters(ranges)
    filtered_df = apply_filters(df, filters)

    prediction_input = build_prediction_input(ranges)
    input_df = pd.DataFrame([prediction_input], columns=FEATURES)
    predicted_yield = float(model.predict(input_df)[0])

    target_min = metrics["target_min"]
    target_max = metrics["target_max"]
    filtered_average = (
        round(float(filtered_df[TARGET].mean()), 2) if not filtered_df.empty else None
    )

    kpis = {
        "predicted_yield": round(predicted_yield, 2),
        "predicted_percent": percent(predicted_yield, target_min, target_max),
        "dataset_average": metrics["target_mean"],
        "filtered_average": filtered_average,
        "filtered_rows": int(len(filtered_df)),
        "total_rows": int(len(df)),
        "r2_percent": metrics["r2_score"] * 100,
        "rmse": metrics["rmse"],
    }

    feature_cards = []
    for feature in FEATURES:
        value = prediction_input[feature]
        feature_cards.append(
            {
                "name": DISPLAY_NAMES[feature],
                "value": value,
                "percent": percent(value, ranges[feature]["min"], ranges[feature]["max"]),
                "min": ranges[feature]["min"],
                "max": ranges[feature]["max"],
            }
        )

    scatter_feature = request.args.get("scatter_feature", "fertilizer_kg")
    if scatter_feature not in FEATURES:
        scatter_feature = "fertilizer_kg"

    return render_template(
        "index.html",
        features=FEATURES,
        display_names=DISPLAY_NAMES,
        filters=filters,
        ranges=ranges,
        values=prediction_input,
        kpis=kpis,
        metrics=metrics,
        feature_cards=feature_cards,
        histogram=make_histogram(filtered_df[TARGET]),
        feature_distribution=make_feature_distribution(filtered_df if not filtered_df.empty else df),
        correlations=make_correlation_chart(df),
        scatter_feature=scatter_feature,
        scatter_points=make_scatter_points(filtered_df if not filtered_df.empty else df, scatter_feature),
        suggestions=make_suggestions(df, prediction_input, predicted_yield, metrics),
    )


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug)
