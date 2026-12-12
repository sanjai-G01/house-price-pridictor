from pathlib import Path

import pandas as pd
import pytest

from src.model import (
    FEATURES,
    get_model_coefficients,
    load_india_data,
    predict_national_baseline,
    predict_price,
    prepare_training_data,
    train_model,
    validate_data,
)

DATA_PATH = Path(__file__).parents[1] / "data" / "India_House_Prices_2023.csv"


def test_model_trains_saves_loads_and_predicts(tmp_path):
    from src.model import load_model

    model_path = tmp_path / "models" / "house_price.joblib"
    data = load_india_data(DATA_PATH).head(120)
    bundle = train_model(data, model_path, data_source="India test records")
    loaded = load_model(model_path)

    assert model_path.exists()
    assert bundle["rows"] == 120
    assert bundle["metrics"]["mae"] >= 0
    assert bundle["national_metrics"]["mae"] >= 0
    assert bundle["coefficients"]
    assert get_model_coefficients(loaded["pipeline"]) == loaded["coefficients"]
    assert loaded["data_source"] == "India test records"
    assert loaded["feature_options"]["states"]
    assert isinstance(
        predict_price(loaded, data.iloc[0][FEATURES].to_dict()),
        float,
    )
    assert predict_national_baseline(
        loaded,
        {
            "area_sqft": 1600,
            "bedrooms": 3,
            "bathrooms": 2,
            "property_type": "Apartment",
        },
    ) > 0


def test_source_data_keeps_sale_rows_maps_state_and_converts_area():
    source = pd.DataFrame({
        "exactPrice": [10_000_000, 20_000_000, 20_000_000, 30_000_000] * 5 + [30_000_000, 10_000_000],
        "RentOrSale": ["Sale"] * 21 + ["Rent"],
        "propertyType": ["Apartment"] * 20 + ["Penthouse", "Apartment"],
        "city": ["Patna"] * 22,
        "carpetArea": [1000, 100, 1000, 1] * 5 + [1, 1000],
        "carpetAreaUnit": ["Sq-ft", "Sq-m", "Sq-yrd", "Kanal"] * 5 + ["Kanal", "Sq-ft"],
        "bedrooms": [2, 3, 2, 4] * 5 + [4, 2],
        "bathrooms": [1, 2, 2, 3] * 5 + [3, 1],
    })
    prepared = prepare_training_data(source)

    assert len(prepared) == 20
    assert "Penthouse" not in set(prepared["property_type"])
    assert prepared.loc[0, "price"] == 10_000_000
    assert prepared.loc[0, "state"] == "Bihar"
    assert prepared.loc[1, "area_sqft"] == pytest.approx(1_076.39)
    assert prepared.loc[2, "area_sqft"] == 9_000
    assert prepared.loc[3, "area_sqft"] == 5_445


def test_bundled_data_is_sale_only_and_documents_partial_coverage():
    data = load_india_data(DATA_PATH)

    assert len(data) > 1_000
    assert {"Bihar", "Maharashtra", "Uttar Pradesh"}.issubset(set(data["state"]))
    assert "Kerala" not in set(data["state"])


def test_validation_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_data(pd.DataFrame({"area_sqft": [900]}))


def test_validation_requires_enough_clean_rows():
    data = pd.DataFrame(
        {
            "area_sqft": [900] * 10,
            "bedrooms": [2] * 10,
            "bathrooms": [1] * 10,
            "state": ["Bihar"] * 10,
            "city": ["Patna"] * 10,
            "property_type": ["Apartment"] * 10,
            "price": [5_000_000] * 10,
        }
    )
    with pytest.raises(ValueError, match="At least 20 valid rows"):
        validate_data(data)
