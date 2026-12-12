# Hearth Price Studio

An end-to-end house-price model built with Python, Pandas, NumPy, scikit-learn, and Streamlit. By default, it trains on 13,320 historical Bengaluru property listings from the CC0 Kaggle dataset linked below. It cleans real listing fields, fits Linear Regression, evaluates a held-out split, persists the model, and provides interactive estimates.

> This is historical listing data, roughly from 2017, not a live feed or verified final sale-price record. The model's validation scores describe a random holdout from this same historical dataset; they do not establish current-market accuracy. Treat estimates as educational decision support, not a valuation or appraisal.

## Run locally

Python 3.10 or newer is recommended.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. The app loads and cleans the bundled Bengaluru data, then trains a model automatically if no compatible saved model exists. Upload a newer local dataset and press **Train / refresh model** to fit and persist a replacement model.

## Data source and cleaning

The bundled [`Bengaluru_House_Data.csv`](data/Bengaluru_House_Data.csv) comes from [Bengaluru House Price Data on Kaggle](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data), licensed CC0 1.0. The source contains 13,320 listings. Its `price` values are in lakhs; the app multiplies them by 100,000 to convert to INR. Area ranges are converted to their midpoint, non-square-foot units are converted to square feet, bedroom counts are parsed from the `size` field, and incomplete records are removed. Source listings outside ₹1,500–₹25,000 per sq ft are screened as likely outliers; this can exclude unusual low-cost or luxury properties. Locations with fewer than 20 training examples are grouped as `Other`.

## Uploading data

The app accepts the original Bengaluru-style columns (`total_sqft`, `size`, `bath`, `location`, `price`) and applies the same lakh-to-INR conversion. It also accepts a canonical CSV with one property per row and these columns; canonical `price` must already be in INR. Extra columns are ignored.

| Column | Type | Example |
| --- | --- | --- |
| `area_sqft` | number | `1650` |
| `bedrooms` | number | `3` |
| `bathrooms` | number | `2` |
| `location` | category | `Whitefield` |
| `price` | number, INR | `12500000` |

For canonical uploads, `price` must be in INR; `12500000` means ₹1,25,00,000. Keep one currency and consistent units throughout the file. At least 20 complete valid records are required. A random 20% holdout is used for evaluation. Metrics are MAE, RMSE, and R².

## Train from the command line

```powershell
python -c "from src.model import load_bengaluru_data, train_model; data = load_bengaluru_data('data/Bengaluru_House_Data.csv'); print(train_model(data, 'models/house_price_model.joblib')['metrics'])"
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

To deploy, create a Streamlit Community Cloud app from that repository, select `app.py` as the entry point, and let it install `requirements.txt`. Do not commit private data, secrets, or generated model files. When using another dataset, record its source, license, units, and collection date here.
