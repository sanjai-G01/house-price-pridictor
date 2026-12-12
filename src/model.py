from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "price"
MODEL_VERSION = 3
NUMERIC_FEATURES = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "age_years",
    "distance_to_city_km",
]
CATEGORICAL_FEATURES = ["location", "property_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS = FEATURES + [TARGET]


def make_sample_data(rows: int = 800, random_state: int = 42) -> pd.DataFrame:
    """Create clearly synthetic data so the project runs without a download."""
    rng = np.random.default_rng(random_state)
    locations = np.array(["Central", "North", "South", "East", "West"])
    property_types = np.array(["Apartment", "Townhouse", "Detached"])
    location = rng.choice(locations, rows, p=[0.22, 0.2, 0.2, 0.19, 0.19])
    property_type = rng.choice(property_types, rows, p=[0.48, 0.24, 0.28])
    area = rng.integers(550, 3600, rows)
    bedrooms = np.clip(np.round(area / 480 + rng.normal(0, 0.8, rows)), 1, 7).astype(int)
    bathrooms = np.clip(np.round(bedrooms / 1.7 + rng.normal(0, 0.55, rows)), 1, 5).astype(int)
    age = rng.integers(0, 65, rows)
    distance = np.round(rng.uniform(0.5, 28, rows), 1)
    location_premium = pd.Series(location).map(
        {"Central": 2_200_000, "North": 1_000_000, "South": 450_000, "East": 700_000, "West": 1_350_000}
    ).to_numpy()
    type_premium = pd.Series(property_type).map(
        {"Apartment": 0, "Townhouse": 2_500_000, "Detached": 5_500_000}
    ).to_numpy()
    price = (
        1_500_000
        + area * 4_800
        + bedrooms * 175_000
        + bathrooms * 250_000
        - age * 18_000
        - distance * 45_000
        + location_premium
        + type_premium
        + rng.normal(0, 800_000, rows)
    )
    return pd.DataFrame(
        {
            "area_sqft": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age_years": age,
            "distance_to_city_km": distance,
            "location": location,
            "property_type": property_type,
            "price": np.maximum(price, 3_000_000).round(0),
        }
    )


def validate_data(data: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    cleaned = data[REQUIRED_COLUMNS].copy()
    for column in NUMERIC_FEATURES + [TARGET]:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    cleaned = cleaned.dropna(subset=REQUIRED_COLUMNS)
    cleaned = cleaned[(cleaned["area_sqft"] > 0) & (cleaned[TARGET] > 0)]
    cleaned["location"] = cleaned["location"].astype(str).str.strip()
    cleaned["property_type"] = cleaned["property_type"].astype(str).str.strip()
    cleaned = cleaned[(cleaned["location"] != "") & (cleaned["property_type"] != "")]
    if len(cleaned) < 20:
        raise ValueError("At least 20 valid rows are required to train and evaluate the model.")
    return cleaned.reset_index(drop=True)


def get_model_coefficients(pipeline: Pipeline) -> list[dict[str, Any]]:
    feature_names = pipeline.named_steps["preprocessing"].get_feature_names_out()
    coefficients = pipeline.named_steps["regressor"].coef_
    return [
        {
            "feature": name.replace("numeric__", "").replace("categorical__", ""),
            "price_effect": float(coefficient),
        }
        for name, coefficient in zip(feature_names, coefficients)
    ]


def train_model(data: pd.DataFrame, model_path: str | Path | None = None) -> dict[str, Any]:
    cleaned = validate_data(data)
    X = cleaned[FEATURES]
    y = cleaned[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    pipeline = Pipeline(
        [("preprocessing", preprocessing), ("regressor", LinearRegression())]
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    bundle: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "pipeline": pipeline,
        "metrics": {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "r2": float(r2_score(y_test, predictions)),
        },
        "rows": len(cleaned),
        "feature_options": {
            column: sorted(cleaned[column].unique().tolist())
            for column in CATEGORICAL_FEATURES
        },
        "coefficients": get_model_coefficients(pipeline),
        "feature_ranges": {
            column: [float(cleaned[column].min()), float(cleaned[column].max())]
            for column in NUMERIC_FEATURES
        },
    }
    if model_path is not None:
        destination = Path(model_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, destination)
    return bundle


def load_model(model_path: str | Path) -> dict[str, Any]:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"No trained model found at {path}")
    return joblib.load(path)


def predict_price(bundle: dict[str, Any], features: dict[str, Any] | pd.DataFrame) -> float:
    row = features if isinstance(features, pd.DataFrame) else pd.DataFrame([features])
    missing = sorted(set(FEATURES) - set(row.columns))
    if missing:
        raise ValueError(f"Missing prediction features: {', '.join(missing)}")
    return float(bundle["pipeline"].predict(row[FEATURES])[0])
