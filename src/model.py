from __future__ import annotations

import re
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
MODEL_VERSION = 4
NUMERIC_FEATURES = ["area_sqft", "bedrooms", "bathrooms"]
CATEGORICAL_FEATURES = ["location"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS = FEATURES + [TARGET]
SOURCE_COLUMNS = {"total_sqft", "size", "bath", "location", "price"}
MIN_LOCATION_ROWS = 20
MIN_PRICE_PER_SQFT_INR = 1_500
MAX_PRICE_PER_SQFT_INR = 25_000


def _parse_area_sqft(value: Any) -> float:
    if pd.isna(value):
        return float("nan")
    text = str(value).strip().lower().replace(",", "")
    measurements = [float(number) for number in re.findall(r"\d+(?:\.\d+)?", text)]
    if not measurements:
        return float("nan")
    area = sum(measurements) / len(measurements)
    if "meter" in text:
        multiplier = 10.7639
    elif "yard" in text:
        multiplier = 9
    elif "acre" in text:
        multiplier = 43_560
    elif "cent" in text:
        multiplier = 435.6
    elif "guntha" in text:
        multiplier = 1_089
    elif "ground" in text:
        multiplier = 2_400
    elif "perch" in text:
        multiplier = 272.25
    else:
        multiplier = 1
    return area * multiplier


def _parse_bedrooms(value: Any) -> float:
    if pd.isna(value):
        return float("nan")
    text = str(value).strip().lower()
    if re.search(r"\brk\b", text):
        return 0
    match = re.search(r"\d+", text)
    return float(match.group()) if match else float("nan")


def prepare_training_data(data: pd.DataFrame) -> pd.DataFrame:
    is_bengaluru_source = SOURCE_COLUMNS.issubset(data.columns)
    if is_bengaluru_source:
        prepared = pd.DataFrame(
            {
                "area_sqft": data["total_sqft"].map(_parse_area_sqft),
                "bedrooms": data["size"].map(_parse_bedrooms),
                "bathrooms": pd.to_numeric(data["bath"], errors="coerce"),
                "location": data["location"],
                "price": pd.to_numeric(data["price"], errors="coerce") * 100_000,
            }
        )
    elif set(REQUIRED_COLUMNS).issubset(data.columns):
        prepared = data[REQUIRED_COLUMNS].copy()
    else:
        missing_canonical = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
        missing_source = sorted(SOURCE_COLUMNS - set(data.columns))
        raise ValueError(
            "CSV must use either canonical columns "
            f"({', '.join(REQUIRED_COLUMNS)}) or Bengaluru source columns "
            f"({', '.join(sorted(SOURCE_COLUMNS))}). Missing canonical columns: "
            f"{', '.join(missing_canonical)}."
        )
    cleaned = validate_data(prepared)
    if is_bengaluru_source:
        price_per_sqft = cleaned[TARGET] / cleaned["area_sqft"]
        cleaned = cleaned[
            price_per_sqft.between(
                MIN_PRICE_PER_SQFT_INR, MAX_PRICE_PER_SQFT_INR
            )
        ].reset_index(drop=True)
        if len(cleaned) < 20:
            raise ValueError("Too few Bengaluru records remain after price-per-square-foot screening.")
    return cleaned


def load_bengaluru_data(path: str | Path) -> pd.DataFrame:
    return prepare_training_data(pd.read_csv(path))


def validate_data(data: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    cleaned = data[REQUIRED_COLUMNS].copy()
    for column in NUMERIC_FEATURES + [TARGET]:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    cleaned = cleaned.dropna(subset=REQUIRED_COLUMNS)
    cleaned = cleaned[
        (cleaned["area_sqft"] > 0)
        & (cleaned["bedrooms"] >= 0)
        & (cleaned["bathrooms"] > 0)
        & (cleaned[TARGET] > 0)
    ]
    cleaned["location"] = cleaned["location"].astype(str).str.strip()
    cleaned = cleaned[cleaned["location"] != ""]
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


def train_model(
    data: pd.DataFrame,
    model_path: str | Path | None = None,
    data_source: str = "Uploaded CSV",
) -> dict[str, Any]:
    cleaned = prepare_training_data(data)
    X = cleaned[FEATURES]
    y = cleaned[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    common_locations = set(
        X_train["location"].value_counts().loc[lambda counts: counts >= MIN_LOCATION_ROWS].index
    )
    if not common_locations:
        common_locations = set(X_train["location"].unique())
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train["location"] = X_train["location"].where(
        X_train["location"].isin(common_locations), "Other"
    )
    X_test["location"] = X_test["location"].where(
        X_test["location"].isin(common_locations), "Other"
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
        "data_source": data_source,
        "pipeline": pipeline,
        "metrics": {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "r2": float(r2_score(y_test, predictions)),
        },
        "rows": len(cleaned),
        "feature_options": {
            "location": sorted(X_train["location"].unique().tolist())
        },
        "common_locations": sorted(common_locations),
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
    row = row[FEATURES].copy()
    if "common_locations" in bundle:
        row["location"] = row["location"].where(
            row["location"].isin(bundle["common_locations"]), "Other"
        )
    return float(bundle["pipeline"].predict(row)[0])
