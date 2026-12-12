# India House Price Studio

A Streamlit house-price model built with Python, Pandas, NumPy, scikit-learn, and Linear Regression. It uses a public 2023 MagicBricks listing scrape, keeps sale listings separate from rentals, converts listing areas to square feet, maps cities to states, and displays estimates in INR.

> This is historical asking-price data, not a live feed or verified transaction record. The bundled source supports 8 States plus Chandigarh directly. For other States/UTs, the app provides a clearly labeled national baseline that does not learn state or city price differences. Upload local sale data for a regional model. Metrics are from a random holdout in this historical dataset and do not establish current-market accuracy.

## Run locally

Python 3.10 or newer is recommended.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. The app loads and cleans the bundled India dataset, then trains a model automatically if no compatible saved model exists. Upload a recent canonical CSV and press **Train / refresh model** to fit and persist a replacement model.

## Data Source and Cleaning

The bundled [`India_House_Prices_2023.csv`](data/India_House_Prices_2023.csv) is from [House Prices in India 2023 on Kaggle](https://www.kaggle.com/datasets/rajarshiroy0123/house-prices-in-india-2023), marked CC0 1.0. Its publisher describes the data as scraped from MagicBricks and says it covers metropolitan areas. The app filters `RentOrSale` to `Sale`, removes Penthouse records, maps the source's named cities to States/UTs, converts supported carpet-area units to square feet, and excludes rows with missing area, unknown cities, or prices outside ₹1,000–₹1,50,000 per sq ft. The source's `exactPrice` is interpreted as INR. Only about 6,099 of the original 27,900 mixed sale/rent rows remain after cleaning.

## State Coverage

The bundled sale records support Bihar, Chandigarh, Chhattisgarh, Goa, Madhya Pradesh, Maharashtra, Rajasthan, Uttar Pradesh, and Uttarakhand. Sikkim has too few cleaned sale records to train a reliable regional category. These regions use the state-aware model; uncovered regions use a pooled national baseline trained without state or city features. That fallback is an approximation, not an inferred local market rate. The app requires at least 50 training rows for a State/UT to enable direct estimates.

## Uploading Data

For all-India coverage, upload a canonical CSV with one sale listing per row and these columns. Extra columns are ignored. Canonical `price` must already be in INR.

| Column | Type | Example |
| --- | --- | --- |
| `area_sqft` | number | `1650` |
| `bedrooms` | number | `3` |
| `bathrooms` | number | `2` |
| `state` | Indian State/UT | `Maharashtra` |
| `city` | city | `Mumbai` |
| `property_type` | category | `Apartment` |
| `price` | number, INR | `12500000` |

`12500000` means ₹1,25,00,000. Use sale prices, not monthly rents, and keep price and area units consistent. At least 20 complete rows are required overall; each State/UT needs at least 50 training rows before direct regional estimates are enabled. A random 20% holdout is used for evaluation. On the bundled data without Penthouses, the regional model has MAE about ₹89 lakh, RMSE about ₹1.61 crore, and R² about 0.671; the national baseline has MAE about ₹1.17 crore, RMSE about ₹1.94 crore, and R² about 0.522. The errors are a warning that predictions are rough comparisons, not appraisals.

## Train from the command line

```powershell
python -c "from src.model import load_india_data, train_model; data = load_india_data('data/India_House_Prices_2023.csv'); print(train_model(data, 'models/house_price_model.joblib')['metrics'])"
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
