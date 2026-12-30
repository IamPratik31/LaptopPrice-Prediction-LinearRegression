"""LaptopPrice AI | Streamlit deployment entry point."""
import html

import altair as alt
import pandas as pd
import streamlit as st

from model import DATA_PATH, predict_price, train_model

st.set_page_config(
    page_title="LaptopPrice AI",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .block-container {max-width: 1240px; padding-top: 2.5rem; padding-bottom: 2.5rem;}
      [data-testid="stHeader"] {background: transparent;}
      [data-testid="stAppViewContainer"] {background: #f4f7fb;}
      .hero {position: relative; overflow: hidden; border-radius: 22px;
        padding: 34px 38px; color: white; background: linear-gradient(115deg,#111d3a 0%,#182b56 62%,#235b9a 100%);
        box-shadow: 0 12px 32px #18365a20; margin-bottom: 16px;}
      .hero:after {content:""; position:absolute; width:280px; height:280px;
        right:-50px; top:-100px; border:1px solid #ffffff22; border-radius:50%;
        box-shadow: 0 0 0 36px #ffffff09,0 0 0 72px #ffffff07; pointer-events:none;}
      .hero .eyebrow {font-size:12px; color:#b5dcff; letter-spacing:1.5px; font-weight:700;}
      .hero h1 {font-size:clamp(30px,4vw,46px); color:#fff; padding:8px 0 4px; line-height:1.1; margin:0; letter-spacing:-1.5px;}
      .hero p {font-size:16px; color:#d5e3f5; max-width:650px; margin:10px 0 0;}
      div[data-testid="stVerticalBlockBorderWrapper"] {background:#fff; border-radius:18px; border-color:#e0e7ef; box-shadow:0 4px 18px #23446708;}
      [data-testid="stForm"] {background:#fff; border:1px solid #e0e7ef; border-radius:18px; padding:22px;}
      [data-testid="stMetric"] {background:#fff; padding:16px; border:1px solid #e0e7ef; border-radius:14px;}
      [data-testid="stMetricValue"] {font-weight:700; letter-spacing:-0.8px;}
      .price-card {background:linear-gradient(140deg,#0c766e,#115f7a); color:#fff;
        padding:26px; border-radius:17px; margin: 6px 0 12px; box-shadow:0 10px 20px #0c766e18;}
      .price-label {color:#d1fae5; font-size:13px; font-weight:600;}
      .price {font-size:clamp(31px,4.4vw,51px); font-weight:760; letter-spacing:-2px; line-height:1.2; margin:10px 0;}
      .price-description {color:#d7f2ef;font-size:13px;}
      .spec-row {display:flex; justify-content:space-between; gap:10px; border-bottom:1px solid #e3e9f0; padding:10px 0; font-size:14px; color:#52647a;}
      .spec-row strong {color:#16243b;text-align:right;}
      .stButton button, .stFormSubmitButton button, .stDownloadButton button {border-radius:11px; font-weight:650; min-height:42px;}
      .stTabs [data-baseweb="tab-list"] {gap:24px; margin: 6px 0 10px;}
      .stTabs [data-baseweb="tab"] {font-weight:600;}
      .note {color:#52647a;font-size:13px;line-height:1.5;}
      .footer {text-align:center;color:#64748b;font-size:13px;margin-top:26px;}
      @media(max-width:650px) {.block-container{padding:1.3rem 1rem;} .hero{padding:24px;} .hero p{font-size:14px;} .stTabs [data-baseweb="tab-list"]{gap:12px;}}
    </style>
    <div class="hero">
      <div class="eyebrow">LAPTOPPRICE AI</div>
      <h1>Find your laptop's estimated price.</h1>
      <p>Configure laptop specifications and get an instant price estimate in Indian rupees using multiple linear regression.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(dataset_mtime_ns):
    return train_model()


def inr(value, decimals=0):
    return f"₹{value:,.{decimals}f}"


def options(column):
    return sorted(data[column].unique().tolist())


def choose(label, column, default, formatter=str):
    values = options(column)
    return st.selectbox(label, values, index=values.index(default),
                        format_func=formatter)


try:
    model, data, metrics, comparison = load_model(DATA_PATH.stat().st_mtime_ns)
except Exception as exc:
    st.error("Could not train the model. Make sure the included CSV is beside app.py.")
    st.exception(exc)
    st.stop()

predict_tab, performance_tab, dataset_tab = st.tabs(
    ["Price predictor", "Model performance", "Dataset explorer"]
)

default_specs = {
    "Brand": "HP", "RAM_GB": 16, "SSD_GB": 512, "Processor_Gen": 12,
    "Processor_Speed_GHz": 3.5, "Graphics_GB": 2,
}
if "submitted_specs" not in st.session_state:
    st.session_state.submitted_specs = default_specs.copy()

with predict_tab:
    left, right = st.columns([1.12, 1], gap="large")
    with left:
        with st.form("laptop_configuration", border=True):
            st.subheader("Laptop specifications")
            st.caption("Choose the hardware configuration to estimate its price.")
            first, second = st.columns(2)
            with first:
                brand = choose("Brand", "Brand", "HP")
                ram = choose("RAM", "RAM_GB", 16, lambda x: f"{x} GB")
                generation = choose("Processor generation", "Processor_Gen", 12, lambda x: f"Gen {x}")
            with second:
                ssd = choose("SSD storage", "SSD_GB", 512, lambda x: f"{x} GB" if x < 1024 else "1 TB")
                graphics = choose("Graphics memory", "Graphics_GB", 2, lambda x: "Integrated / 0 GB" if x == 0 else f"{x} GB")
                speed = st.slider(
                    "Processor speed (GHz)", float(data.Processor_Speed_GHz.min()),
                    float(data.Processor_Speed_GHz.max()), 3.5, 0.1,
                    format="%.1f GHz",
                )
            if st.form_submit_button("Predict laptop price", type="primary", use_container_width=True):
                st.session_state.submitted_specs = {
                    "Brand": brand, "RAM_GB": ram, "SSD_GB": ssd,
                    "Processor_Gen": generation, "Processor_Speed_GHz": speed,
                    "Graphics_GB": graphics,
                }
            st.caption("Input options are limited to the configurations and speed range in the training data.")

    with right:
        specs = st.session_state.submitted_specs
        price = predict_price(model, specs)
        with st.container(border=True):
            st.subheader("Your estimate")
            st.markdown(
                f'<div class="price-card"><div class="price-label">Predicted laptop price</div>'
                f'<div class="price">{inr(price, 2)}</div>'
                f'<div class="price-description">Typical absolute test error: {inr(metrics["mae"])}</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown("**Selected configuration**")
            rows = [
                ("Brand", specs["Brand"]),
                ("RAM / SSD", f'{specs["RAM_GB"]} GB / {specs["SSD_GB"]} GB'),
                ("Processor", f'Gen {specs["Processor_Gen"]} · {specs["Processor_Speed_GHz"]:.1f} GHz'),
                ("Graphics", f'{specs["Graphics_GB"]} GB'),
            ]
            for label, value in rows:
                st.markdown(f'<div class="spec-row">{html.escape(label)}<strong>{html.escape(str(value))}</strong></div>', unsafe_allow_html=True)
            result = pd.DataFrame([{**specs, "Predicted_Price_INR": round(price, 2)}])
            st.download_button("Download estimate (CSV)", result.to_csv(index=False),
                               file_name="laptop_price_estimate.csv", mime="text/csv",
                               use_container_width=True)
            st.caption("An academic estimate, not a live retail quote or guaranteed selling price.")

with performance_tab:
    st.subheader("Regression model evaluation")
    st.caption(f"80:20 train/test split · {len(data) - len(comparison)} training records · {len(comparison)} test records · random state 42")
    a, b, c, d = st.columns(4)
    a.metric("R² score", f'{metrics["r2"]:.4f}', help="Fraction of test-price variance explained by the model.")
    b.metric("MAE", inr(metrics["mae"], 2))
    c.metric("RMSE", inr(metrics["rmse"], 2))
    d.metric("MSE (₹²)", f'{metrics["mse"]:,.2f}')
    with st.container(border=True):
        st.subheader("Actual vs predicted prices")
        st.caption("Points close to the dashed reference line represent more accurate predictions.")
        minimum = float(min(comparison["Actual Price"].min(), comparison["Predicted Price"].min()))
        maximum = float(max(comparison["Actual Price"].max(), comparison["Predicted Price"].max()))
        diag = pd.DataFrame({"Actual Price": [minimum, maximum], "Predicted Price": [minimum, maximum]})
        base = alt.Chart(comparison).mark_circle(size=85, opacity=.85, color="#147d91").encode(
            x=alt.X("Actual Price:Q", title="Actual price (₹)", scale=alt.Scale(zero=False), axis=alt.Axis(format=",.0f")),
            y=alt.Y("Predicted Price:Q", title="Predicted price (₹)", scale=alt.Scale(zero=False), axis=alt.Axis(format=",.0f")),
            tooltip=[alt.Tooltip("Actual Price:Q", format=",.0f"), alt.Tooltip("Predicted Price:Q", format=",.2f"), alt.Tooltip("Absolute Error:Q", format=",.2f")],
        )
        line = alt.Chart(diag).mark_line(color="#94a3b8", strokeDash=[6, 5]).encode(x="Actual Price:Q", y="Predicted Price:Q")
        st.altair_chart((line + base).properties(height=320), use_container_width=True)
        with st.expander("View individual test predictions"):
            st.dataframe(comparison.round(2), hide_index=True, use_container_width=True)
            st.download_button("Download test results", comparison.round(2).to_csv(index=False),
                               "test_predictions.csv", "text/csv")
    st.caption("The model is evaluated on held-out rows. R² is not classification accuracy.")

with dataset_tab:
    st.subheader("Explore the laptop dataset")
    selected_brands = st.multiselect("Filter by brand", options("Brand"), default=options("Brand"))
    filtered = data[data.Brand.isin(selected_brands)]
    a, b, c = st.columns(3)
    a.metric("Laptop records", f"{len(filtered):,}")
    b.metric("Brands", str(filtered.Brand.nunique()))
    c.metric("Average price", inr(filtered.Price_INR.mean()) if not filtered.empty else "—")
    if filtered.empty:
        st.info("Select at least one brand to see prices.")
    else:
        st.subheader("Average price by brand")
        avg = filtered.groupby("Brand", as_index=False)["Price_INR"].mean()
        bars = alt.Chart(avg).mark_bar(color="#147d91", cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X("Brand:N", sort="-y", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Price_INR:Q", title="Average price (₹)", axis=alt.Axis(format=",.0f")),
            tooltip=["Brand:N", alt.Tooltip("Price_INR:Q", title="Average price", format=",.2f")],
        )
        st.altair_chart(bars.properties(height=260), use_container_width=True)
    st.caption(f"Showing {len(filtered)} of {len(data)} records")
    st.dataframe(filtered, hide_index=True, use_container_width=True)
    st.download_button("Download dataset (CSV)", filtered.to_csv(index=False),
                       "laptop_price_data.csv", "text/csv")

st.markdown('<div class="footer">RCA Activity 01 · Multiple Linear Regression · Pratik Laxman Chavan</div>', unsafe_allow_html=True)
