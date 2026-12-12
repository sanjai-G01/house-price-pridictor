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
MODEL_VERSION = 8
NUMERIC_FEATURES = ["area_sqft", "bedrooms", "bathrooms"]
CATEGORICAL_FEATURES = ["state", "city", "property_type"]
NATIONAL_FEATURES = NUMERIC_FEATURES + ["property_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS = FEATURES + [TARGET]
INDIA_SOURCE_COLUMNS = {
    "exactPrice",
    "RentOrSale",
    "propertyType",
    "city",
    "carpetArea",
    "carpetAreaUnit",
    "bedrooms",
    "bathrooms",
}
MIN_STATE_ROWS = 50
MIN_CATEGORY_ROWS = 20
EXCLUDED_PROPERTY_TYPES = {"penthouse"}
MIN_PRICE_PER_SQFT_INR = 1_000
MAX_PRICE_PER_SQFT_INR = 150_000
INDIAN_STATES_AND_UTS = [
    "Andhra Pradesh",
    "Arunachal Pradesh",
    "Assam",
    "Bihar",
    "Chhattisgarh",
    "Goa",
    "Gujarat",
    "Haryana",
    "Himachal Pradesh",
    "Jharkhand",
    "Karnataka",
    "Kerala",
    "Madhya Pradesh",
    "Maharashtra",
    "Manipur",
    "Meghalaya",
    "Mizoram",
    "Nagaland",
    "Odisha",
    "Punjab",
    "Rajasthan",
    "Sikkim",
    "Tamil Nadu",
    "Telangana",
    "Tripura",
    "Uttar Pradesh",
    "Uttarakhand",
    "West Bengal",
    "Andaman and Nicobar Islands",
    "Chandigarh",
    "Dadra and Nagar Haveli and Daman and Diu",
    "Delhi",
    "Jammu and Kashmir",
    "Ladakh",
    "Lakshadweep",
    "Puducherry",
]
CITY_TO_STATE = {
    "Agartala": "Tripura",
    "Bengaluru": "Karnataka",
    "Bhopal": "Madhya Pradesh",
    "Chandigarh": "Chandigarh",
    "Chennai": "Tamil Nadu",
    "Dehradun": "Uttarakhand",
    "Gandhinagar": "Gujarat",
    "Gangtok": "Sikkim",
    "Goa": "Goa",
    "Hyderabad": "Telangana",
    "Jaipur": "Rajasthan",
    "Kolkata": "West Bengal",
    "Lucknow": "Uttar Pradesh",
    "Mumbai": "Maharashtra",
    "New Delhi": "Delhi",
    "Patna": "Bihar",
    "Raipur": "Chhattisgarh",
}
AREA_UNIT_TO_SQFT = {
    "sq-ft": 1,
    "sq-m": 10.7639,
    "sq-yrd": 9,
    "kanal": 5_445,
    "marla": 272.25,
    "acre": 43_560,
}


def _parse_carpet_area(value: Any, unit: Any) -> float:
    if pd.isna(value) or pd.isna(unit):
        return float("nan")
    try:
        area = float(value)
    except (TypeError, ValueError):
        return float("nan")
    multiplier = AREA_UNIT_TO_SQFT.get(str(unit).strip().lower())
    return area * multiplier if multiplier is not None else float("nan")


def prepare_training_data(data: pd.DataFrame) -> pd.DataFrame:
    is_india_source = INDIA_SOURCE_COLUMNS.issubset(data.columns)
    if is_india_source:
        sale_rows = data.loc[data["RentOrSale"].astype(str).str.strip().str.lower() == "sale"].copy()
        city = sale_rows["city"].astype(str).str.strip().replace(
            {"Bangalore": "Bengaluru", "New-Delhi": "New Delhi"}
        )
        prepared = pd.DataFrame(
            {
                "area_sqft": [
                    _parse_carpet_area(area, unit)
                    for area, unit in zip(sale_rows["carpetArea"], sale_rows["carpetAreaUnit"])
                ],
                "bedrooms": pd.to_numeric(sale_rows["bedrooms"], errors="coerce"),
                "bathrooms": pd.to_numeric(sale_rows["bathrooms"], errors="coerce"),
                "state": city.map(CITY_TO_STATE),
                "city": city,
                "property_type": sale_rows["propertyType"],
                "price": pd.to_numeric(sale_rows["exactPrice"], errors="coerce"),
            }
        )
    elif set(REQUIRED_COLUMNS).issubset(data.columns):
        prepared = data[REQUIRED_COLUMNS].copy()
    else:
        missing_canonical = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
        raise ValueError(
            "CSV must use canonical columns "
            f"({', '.join(REQUIRED_COLUMNS)}) or the India 2023 source schema. "
            f"Missing canonical columns: {', '.join(missing_canonical)}."
        )
    prepared = prepared.loc[
        ~prepared["property_type"].astype(str).str.strip().str.casefold().isin(
            EXCLUDED_PROPERTY_TYPES
        )
    ]
    cleaned = validate_data(prepared)
    if is_india_source:
        price_per_sqft = cleaned[TARGET] / cleaned["area_sqft"]
        cleaned = cleaned[
            price_per_sqft.between(
                MIN_PRICE_PER_SQFT_INR, MAX_PRICE_PER_SQFT_INR
            )
        ].reset_index(drop=True)
        if len(cleaned) < 20:
            raise ValueError("Too few sale listings remain after data cleaning.")
    return cleaned


def load_india_data(path: str | Path) -> pd.DataFrame:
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
    for column in CATEGORICAL_FEATURES:
        cleaned[column] = cleaned[column].astype(str).str.strip()
        cleaned = cleaned[cleaned[column] != ""]
    unknown_states = sorted(set(cleaned["state"]) - set(INDIAN_STATES_AND_UTS))
    if unknown_states:
        raise ValueError(f"Unknown Indian States/UTs: {', '.join(unknown_states)}")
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


def _make_pipeline(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    preprocessing = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )
    return Pipeline(
        [("preprocessing", preprocessing), ("regressor", LinearRegression())]
    )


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
    common_values: dict[str, list[str]] = {}
    X_train = X_train.copy()
    X_test = X_test.copy()
    for column in CATEGORICAL_FEATURES:
        minimum_rows = MIN_STATE_ROWS if column == "state" else MIN_CATEGORY_ROWS
        counts = X_train[column].value_counts()
        common = set(counts[counts >= minimum_rows].index)
        if not common:
            common = set(counts.index)
        common_values[column] = sorted(common)
        X_train[column] = X_train[column].where(X_train[column].isin(common), "Other")
        X_test[column] = X_test[column].where(X_test[column].isin(common), "Other")
    pipeline = _make_pipeline(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    national_pipeline = _make_pipeline(NUMERIC_FEATURES, ["property_type"])
    national_pipeline.fit(X_train[NATIONAL_FEATURES], y_train)
    national_predictions = national_pipeline.predict(X_test[NATIONAL_FEATURES])
    bundle: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "data_source": data_source,
        "pipeline": pipeline,
        "metrics": {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "r2": float(r2_score(y_test, predictions)),
        },
        "national_metrics": {
            "mae": float(mean_absolute_error(y_test, national_predictions)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, national_predictions))),
            "r2": float(r2_score(y_test, national_predictions)),
        },
        "national_pipeline": national_pipeline,
        "national_coefficients": get_model_coefficients(national_pipeline),
        "rows": len(cleaned),
        "feature_options": {
            "states": sorted(
                state for state in common_values["state"] if state != "Other"
            ),
            "cities_by_state": {
                state: sorted(
                    city
                    for city in X_train.loc[X_train["state"] == state, "city"].unique()
                    if city != "Other"
                )
                for state in common_values["state"]
                if state != "Other"
            },
            "property_type": sorted(X_train["property_type"].unique().tolist()),
        },
        "state_counts": {
            state: int(count) for state, count in cleaned["state"].value_counts().items()
        },
        "common_values": common_values,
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
    for column in CATEGORICAL_FEATURES:
        common = bundle.get("common_values", {}).get(column)
        if common is not None:
            row[column] = row[column].where(row[column].isin(common), "Other")
    return float(bundle["pipeline"].predict(row)[0])


def predict_national_baseline(bundle: dict[str, Any], features: dict[str, Any]) -> float:
    row = pd.DataFrame([features])
    missing = sorted(set(NATIONAL_FEATURES) - set(row.columns))
    if missing:
        raise ValueError(f"Missing approximate prediction features: {', '.join(missing)}")
    return float(bundle["national_pipeline"].predict(row[NATIONAL_FEATURES])[0])
