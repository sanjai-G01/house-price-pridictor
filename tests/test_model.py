from pathlib import Path

import pandas as pd
import pytest

from src.model import (
    get_model_coefficients,
    load_bengaluru_data,
    predict_price,
    prepare_training_data,
    train_model,
    validate_data,
)

DATA_PATH = Path(__file__).parents[1] / "data" / "Bengaluru_House_Data.csv"


def test_model_trains_saves_loads_and_predicts(tmp_path):
    from src.model import load_model

    model_path = tmp_path / "models" / "house_price.joblib"
    data = load_bengaluru_data(DATA_PATH).head(120)
    bundle = train_model(data, model_path, data_source="Bengaluru test records")
    loaded = load_model(model_path)

    assert model_path.exists()
    assert bundle["rows"] == 120
    assert bundle["metrics"]["mae"] >= 0
    assert bundle["coefficients"]
    assert get_model_coefficients(loaded["pipeline"]) == loaded["coefficients"]
    assert loaded["data_source"] == "Bengaluru test records"
    assert isinstance(
        predict_price(
            loaded,
            {
                "area_sqft": 1600,
                "bedrooms": 3,
                "bathrooms": 2,
                "location": "Whitefield",
            },
        ),
        float,
    )


def test_source_data_converts_ranges_units_and_lakh_prices():
    source = pd.DataFrame(
        {
            "total_sqft": ["1000", "100 - 200", "1000Sq. Meter", "1Guntha"] * 5,
            "size": ["2 BHK", "1 RK", "3 Bedroom", "4 BHK"] * 5,
            "bath": [2, 1, 2, 3] * 5,
            "location": ["Whitefield", "Indiranagar", "Electronic City", "Hebbal"] * 5,
            "price": [100, 25, 200, 75] * 5,
        }
    )
    prepared = prepare_training_data(source)

    assert prepared.loc[0, "price"] == 10_000_000
    assert prepared.loc[1, "area_sqft"] == 150
    assert prepared.loc[1, "bedrooms"] == 0
    assert prepared.loc[2, "area_sqft"] == pytest.approx(10_763.9)
    assert prepared.loc[3, "area_sqft"] == 1_089


def test_validation_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_data(pd.DataFrame({"area_sqft": [900]}))


def test_validation_requires_enough_clean_rows():
    data = pd.DataFrame(
        {
            "area_sqft": [900] * 10,
            "bedrooms": [2] * 10,
            "bathrooms": [1] * 10,
            "location": ["Whitefield"] * 10,
            "price": [5_000_000] * 10,
        }
    )
    with pytest.raises(ValueError, match="At least 20 valid rows"):
        validate_data(data)
