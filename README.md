# Hearth Price Studio

An original end-to-end house-price prediction project built with Python, Pandas, NumPy, scikit-learn, and Streamlit. It demonstrates data cleaning, exploratory previews, categorical feature encoding, Linear Regression, held-out evaluation, model persistence, and interactive predictions.

> The built-in dataset is generated synthetic data for a reliable, offline-friendly demo. Its metrics and predictions are not evidence of real-world accuracy. Upload a properly sourced local housing dataset before drawing conclusions.

## Run locally

Python 3.10 or newer is recommended.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. Press **Train / refresh model** after uploading a CSV to fit and save a model for your dataset. Without an upload, the app trains its sample model automatically on first launch.

## CSV format

The CSV must include one row per property and these columns. Extra columns are ignored.

| Column | Type | Example |
| --- | --- | --- |
| `area_sqft` | number | `1650` |
| `bedrooms` | number | `3` |
| `bathrooms` | number | `2` |
| `age_years` | number | `12` |
| `distance_to_city_km` | number | `7.5` |
| `location` | category | `North` |
| `property_type` | category | `Apartment` |
| `price` | number | `12500000` |

`price` must be in Indian rupees (INR); for example, `12500000` means ₹1,25,00,000. Keep one currency and consistent units throughout the file. At least 20 complete, valid rows are required. Rows with missing or non-numeric required values and non-positive area or price are removed. A random 20% holdout is used for evaluation. Metrics are MAE, RMSE, and R².

## Train from the command line

```powershell
python -c "from src.model import make_sample_data, train_model; print(train_model(make_sample_data(), 'models/house_price_model.joblib')['metrics'])"
```

The model artifact is written to `models/house_price_model.joblib` and intentionally excluded from Git. It can always be recreated from the app or command above.

## Tests

```powershell
python -m pytest
```

## GitHub and deployment

Create a new GitHub repository, then from this project directory run:

```powershell
git init
git add .
git commit -m "Build house price prediction app"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/house-price-prediction.git
git push -u origin main
```

To deploy, create a Streamlit Community Cloud app from that repository, select `app.py` as the entry point, and let it install `requirements.txt`. Do not commit private data, secrets, or generated model files. Add a dataset source and attribution to this README when replacing the demo data with a real dataset.
