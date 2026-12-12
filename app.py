from pathlib import Path

import pandas as pd
import streamlit as st

from src.formatting import format_inr
from src.model import (
    CATEGORICAL_FEATURES,
    INDIAN_STATES_AND_UTS,
    MODEL_VERSION,
    NUMERIC_FEATURES,
    TARGET,
    get_model_coefficients,
    load_india_data,
    load_model,
    predict_national_baseline,
    predict_price,
    prepare_training_data,
    train_model,
)

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "house_price_model.joblib"
DATA_PATH = ROOT / "data" / "India_House_Prices_2023.csv"

st.set_page_config(page_title="Hearth | India House Price Studio", page_icon="⌂", layout="wide")
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
    :root { color-scheme:dark; --ink:#edf2e8; --muted:#a0afa6; --paper:#0e1513; --panel:#151e1b; --green:#a6d0a4; --lime:#d8ee78; --line:#2b3933; }
    .stApp { background:linear-gradient(135deg,#111a17 0%,#0d1412 52%,#121a17 100%); color:var(--ink); font-family:'DM Sans',sans-serif; }
    [data-testid="stAppViewContainer"] { background:repeating-linear-gradient(0deg,transparent 0,transparent 47px,rgba(177,205,181,.025) 48px),repeating-linear-gradient(90deg,transparent 0,transparent 47px,rgba(177,205,181,.025) 48px); }
    [data-testid="stHeader"] { background:rgba(14,21,19,.78); }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#17211d 0%,#111815 100%); border-right:1px solid var(--line); }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:var(--muted); }
    .block-container { max-width:1200px; padding-top:2.5rem; padding-bottom:4rem; }
    h1,h2,h3 { color:var(--ink); font-family:'Playfair Display',serif !important; letter-spacing:0 !important; }
    p, label, [data-testid="stCaptionContainer"] { color:var(--muted); }
    .eyebrow { font:500 11px 'DM Mono',monospace; letter-spacing:1.5px; color:var(--lime); text-transform:uppercase; }
    .hero { border-bottom:1px solid var(--line); padding:0 0 25px; margin-bottom:28px; }
    .hero h1 { font-size:42px; margin:4px 0 7px; }
    .hero p { color:var(--muted); margin:0; max-width:650px; }
    .estimate { background:linear-gradient(115deg,#e4f698,#c6e878); border:1px solid #edfbb5; border-left:5px solid #f5ffd1; color:#152018; border-radius:5px; padding:24px 26px; margin:14px 0 22px; box-shadow:0 14px 32px rgba(0,0,0,.28); }
    .estimate-label { font:700 11px 'DM Mono',monospace; color:#344927; letter-spacing:1.2px; text-transform:uppercase; }
    .estimate-value { font:700 38px 'Playfair Display',serif; color:#111a13; margin-top:5px; }
    .metric { border-top:2px solid var(--green); padding-top:12px; }
    .metric-label { font:500 10px 'DM Mono',monospace; color:var(--muted); text-transform:uppercase; letter-spacing:1px; }
    .metric-value { font-size:21px; font-weight:700; color:var(--ink); margin-top:4px; }
    div.stButton > button[kind="primary"],button[kind="primaryFormSubmit"] { background:var(--lime); border:1px solid var(--lime); color:#172018; font-weight:700; transition:background .16s ease,transform .16s ease; }
    div.stButton > button[kind="primary"] p,[data-testid="stFormSubmitButton"] button p { color:#172018 !important; font-weight:700; }
    div.stButton > button[kind="primary"]:hover,button[kind="primaryFormSubmit"]:hover { background:#e4f698; border-color:#e4f698; color:#172018; transform:translateY(-1px); }
    div.stButton > button,button[kind="secondary"],button[kind="tertiary"] { border-radius:4px; }
    [data-testid="stMetric"] { background:linear-gradient(145deg,#19231f,#141c19); padding:14px 16px; border:1px solid var(--line); border-radius:4px; }
    [data-testid="stMetricLabel"] { color:var(--muted); }
    [data-testid="stMetricValue"] { color:var(--ink); }
    [data-baseweb="input"] > div,[data-baseweb="select"] > div { background:#111916; border-color:#394940; }
    [data-baseweb="input"] input,[data-baseweb="select"] input { color:var(--ink); }
    [data-baseweb="select"] svg { fill:var(--green); }
    [data-testid="stFileUploaderDropzone"] { background:#141d19; border:1px dashed #516458; }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:4px; overflow:hidden; }
    [data-testid="stAlert"] { background:#19231f; border:1px solid var(--line); }
    .note { color:var(--muted); font-size:13px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero"><div class="eyebrow">PROPERTY ANALYTICS / MODEL 01</div>'
    '<h1>India House Price Studio</h1>'
    '<p>Explore listing-based estimates across Indian cities. Train a transparent model on sale records, then test a property profile.</p></div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Model workspace")
    st.caption("All States and Union Territories are available. Regions without direct sale listings use an approximate national baseline.")
    uploaded_file = st.file_uploader("Upload housing CSV", type=["csv"])
    st.caption("Accepts the bundled India 2023 source schema or canonical columns with price in INR.")
    if uploaded_file:
        try:
            training_data = prepare_training_data(pd.read_csv(uploaded_file))
            training_source = f"Uploaded CSV: {uploaded_file.name}"
            st.success(f"Cleaned {len(training_data):,} sale listings")
        except Exception as error:
            st.error(f"Could not read CSV: {error}")
            training_data = load_india_data(DATA_PATH)
            training_source = "Kaggle India 2023 sale listings"
    else:
        training_data = load_india_data(DATA_PATH)
        training_source = "Kaggle India 2023 MagicBricks sale listings"
        st.info(
            f"Using {len(training_data):,} cleaned sale listings. "
            "Historical asking prices; uncovered regions use a pooled national baseline."
        )
    if st.button("Train / refresh model", type="primary", width="stretch"):
        try:
            with st.spinner("Cleaning sale data and fitting Linear Regression..."):
                bundle = train_model(training_data, MODEL_PATH, data_source=training_source)
            st.session_state["model_bundle"] = bundle
            st.success("Model trained and saved.")
        except Exception as error:
            st.error(str(error))

if st.session_state.get("model_bundle", {}).get("model_version") != MODEL_VERSION:
    try:
        saved_bundle = load_model(MODEL_PATH)
        if saved_bundle.get("model_version") != MODEL_VERSION:
            raise ValueError("Saved model uses an older feature schema.")
        st.session_state["model_bundle"] = saved_bundle
    except (FileNotFoundError, KeyError, ValueError):
        st.session_state["model_bundle"] = train_model(
            training_data, MODEL_PATH, data_source=training_source
        )

bundle = st.session_state["model_bundle"]
if "coefficients" not in bundle:
    bundle["coefficients"] = get_model_coefficients(bundle["pipeline"])
    st.session_state["model_bundle"] = bundle
metrics = bundle["metrics"]
left, right = st.columns([1.15, 0.85], gap="large")
with left:
    st.markdown("### Property profile")
    st.caption("Choose any State/UT, then enter property details.")
    ranges = bundle["feature_ranges"]
    supported_states = bundle["feature_options"]["states"]
    st.caption(
        f"Direct sale data covers {len(supported_states)} of {len(INDIAN_STATES_AND_UTS)} States/UTs; "
        "others use an approximate national baseline."
    )
    default_state = "Maharashtra" if "Maharashtra" in supported_states else (
        supported_states[0] if supported_states else INDIAN_STATES_AND_UTS[0]
    )
    selected_state = st.selectbox(
        "State / Union Territory",
        INDIAN_STATES_AND_UTS,
        index=INDIAN_STATES_AND_UTS.index(default_state),
        format_func=lambda state: state if state in supported_states else f"{state} · approximate",
    )
    state_supported = selected_state in bundle["feature_options"]["cities_by_state"]
    if state_supported:
        city_options = bundle["feature_options"]["cities_by_state"][selected_state]
        city = st.selectbox("City", city_options)
        st.caption(
            f"{bundle['state_counts'].get(selected_state, 0):,} training listings for {selected_state}."
        )
    else:
        city = None
        st.info(
            f"No direct sale data for {selected_state}. Using a pooled national baseline; "
            "state and city price differences are not learned. Upload local sale records for a regional estimate."
        )
    with st.form("prediction_form"):
        numeric_left, numeric_right = st.columns(2)
        with numeric_left:
            area_min = max(1, int(ranges["area_sqft"][0]))
            area_max = max(area_min, int(ranges["area_sqft"][1]))
            area = st.number_input(
                "Floor area (sq ft)",
                min_value=area_min,
                max_value=area_max,
                value=min(max(1800, area_min), area_max),
                step=50,
            )
            bedrooms_min = max(0, int(ranges["bedrooms"][0]))
            bedrooms_max = max(bedrooms_min, int(ranges["bedrooms"][1]))
            bedrooms = st.number_input(
                "Bedrooms",
                min_value=bedrooms_min,
                max_value=bedrooms_max,
                value=min(max(2, bedrooms_min), bedrooms_max),
                step=1,
            )
        with numeric_right:
            bathrooms_min = max(1, int(ranges["bathrooms"][0]))
            bathrooms_max = max(bathrooms_min, int(ranges["bathrooms"][1]))
            bathrooms = st.number_input(
                "Bathrooms",
                min_value=bathrooms_min,
                max_value=bathrooms_max,
                value=min(max(2, bathrooms_min), bathrooms_max),
                step=1,
            )
            property_type_options = bundle["feature_options"]["property_type"]
            property_type = st.selectbox("Property type", property_type_options)
        submitted = st.form_submit_button(
            "Estimate property value",
            type="primary",
            width="stretch",
        )
    if submitted:
        try:
            features = {
                "area_sqft": area,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "property_type": property_type,
            }
            if state_supported:
                features.update({"state": selected_state, "city": city})
                estimate = predict_price(bundle, features)
            else:
                estimate = predict_national_baseline(bundle, features)
            estimate_label = (
                "Estimated market value" if state_supported else "Approximate national baseline"
            )
            st.markdown(
                f'<div class="estimate"><div class="estimate-label">{estimate_label}</div>'
                f'<div class="estimate-value">{format_inr(estimate)}</div></div>',
                unsafe_allow_html=True,
            )
            outside_range = any(
                value < ranges[name][0] or value > ranges[name][1]
                for name, value in {
                    "area_sqft": area,
                    "bedrooms": bedrooms,
                    "bathrooms": bathrooms,
                }.items()
            )
            if outside_range:
                st.warning("One or more values are outside the training data range; treat this estimate cautiously.")
            st.caption("Historical listing-based estimate only; not a current appraisal or financial advice.")
        except Exception as error:
            st.error(f"Prediction failed: {error}")

with right:
    st.markdown("### Validation snapshot")
    st.caption(f"Held-out test set · {bundle['rows']:,} cleaned records")
    st.caption(f"Trained on: {bundle.get('data_source', 'saved dataset')}")
    display_metrics = bundle["metrics"] if state_supported else bundle["national_metrics"]
    st.caption("Regional model" if state_supported else "Pooled national model · no state/city adjustment")
    st.metric("Mean absolute error", format_inr(display_metrics["mae"]), help="Average absolute difference between predicted and observed test prices, in INR.")
    st.metric("Root mean squared error", format_inr(display_metrics["rmse"]), help="Penalizes larger prediction errors more heavily, in INR.")
    st.metric("R² score", f"{display_metrics['r2']:.3f}", help="Fraction of test-set price variation explained by the selected model.")
    st.markdown("### Feature signals")
    st.caption("Largest absolute Linear Regression coefficients. Numeric effects are per standard deviation; category effects are relative to the reference category.")
    coefficient_data = pd.DataFrame(
        bundle["coefficients"] if state_supported else bundle["national_coefficients"]
    )
    coefficient_data["abs_effect"] = coefficient_data["price_effect"].abs()
    coefficient_data = coefficient_data.nlargest(6, "abs_effect").drop(columns="abs_effect")
    coefficient_data["price_effect"] = coefficient_data["price_effect"].map(
        lambda value: format_inr(value, show_sign=True)
    )
    st.dataframe(coefficient_data, width="stretch", hide_index=True)
    st.markdown("### Training data")
    st.caption("Expected columns: " + ", ".join(NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]))
    with st.expander("Preview current source data"):
        st.dataframe(training_data.head(12), width="stretch", hide_index=True)
    st.markdown('<p class="note">Linear Regression · StandardScaler · OneHotEncoder</p>', unsafe_allow_html=True)
