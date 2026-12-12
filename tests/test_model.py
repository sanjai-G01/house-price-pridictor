import pandas as pd
import pytest

from src.model import (
    get_model_coefficients,
    make_sample_data,
    predict_price,
    train_model,
    validate_data,
)


def test_model_trains_saves_loads_and_predicts(tmp_path):
    from src.model import load_model

    model_path = tmp_path / "models" / "house_price.joblib"
    bundle = train_model(make_sample_data(rows=120), model_path)
    loaded = load_model(model_path)

    assert model_path.exists()
    assert bundle["rows"] == 120
    assert bundle["metrics"]["mae"] >= 0
    assert bundle["coefficients"]
    assert get_model_coefficients(loaded["pipeline"]) == loaded["coefficients"]
    assert isinstance(
        predict_price(
            loaded,
            {
                "area_sqft": 1600,
                "bedrooms": 3,
                "bathrooms": 2,
                "age_years": 10,
                "distance_to_city_km": 5,
                "location": "Central",
                "property_type": "Apartment",
            },
        ),
        float,
    )


def test_validation_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_data(pd.DataFrame({"area_sqft": [900]}))


def test_validation_requires_enough_clean_rows():
    data = make_sample_data(rows=25).iloc[:10]
    with pytest.raises(ValueError, match="At least 20 valid rows"):
        validate_data(data)
