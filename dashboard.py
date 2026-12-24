
import requests
import pandas as pd
import streamlit as st
import json
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Transaction Forecasting Dashboard",
    page_icon=None,
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"
BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

# --------------------------------------------------
# API HELPERS
# --------------------------------------------------

@st.cache_data(ttl=60)
def get_model_info():
    response = requests.get(f"{API_URL}/model-info", timeout=10)
    response.raise_for_status()
    return response.json()


@st.cache_data
def get_historical_data():
    df = pd.read_csv(ARTIFACT_DIR / "historical_data.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Transaction Analytics")
st.sidebar.caption("Forecasting and Anomaly Detection")

page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Forecasting", "Anomaly Detection", "Model Information"]
)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

try:
    model_info = get_model_info()
    history = get_historical_data()

except Exception as error:
    st.error(f"Unable to load dashboard data: {error}")
    st.info("Ensure FastAPI is running at http://127.0.0.1:8000")
    st.stop()


# --------------------------------------------------
# OVERVIEW PAGE
# --------------------------------------------------

if page == "Overview":

    st.title("Transaction Volume & Revenue Forecasting")
    st.caption(
        "Time-series forecasting and statistical anomaly monitoring"
    )

    st.divider()

    total_transactions = history["TransactionVolume"].sum()
    total_revenue = history["Revenue"].sum()
    avg_transactions = history["TransactionVolume"].mean()
    avg_revenue = history["Revenue"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Transactions",
        f"{total_transactions:,.0f}"
    )

    col2.metric(
        "Total Revenue",
        f"{total_revenue:,.2f}"
    )

    col3.metric(
        "Avg. Daily Transactions",
        f"{avg_transactions:,.1f}"
    )

    col4.metric(
        "Avg. Daily Revenue",
        f"{avg_revenue:,.2f}"
    )

    st.divider()

    st.subheader("Historical Transaction Volume")

    st.line_chart(
        history.set_index("Date")["TransactionVolume"],
        use_container_width=True
    )

    st.subheader("Historical Revenue")

    st.line_chart(
        history.set_index("Date")["Revenue"],
        use_container_width=True
    )

    st.divider()

    st.subheader("Model Performance")

    metrics = model_info["test_metrics"]

    performance = pd.DataFrame(metrics).T
    performance.index.name = "Forecast Target"

    st.dataframe(
        performance,
        use_container_width=True
    )

    st.caption(
        f"Training period: {model_info['training_start']} "
        f"to {model_info['training_end']}"
    )

    st.caption(
        "Dataset: UCI Online Retail II. "
        "This is a retail transaction proxy, not PayPal payment data."
    )

# --------------------------------------------------
# FORECASTING PAGE
# --------------------------------------------------

elif page == "Forecasting":

    st.title("Transaction Forecasting")
    st.caption("Generate future transaction volume and revenue predictions.")

    horizon = st.slider(
        "Forecast Horizon (Days)",
        min_value=1,
        max_value=30,
        value=7
    )

    if st.button("Generate Forecast", type="primary"):

        try:
            with st.spinner("Generating forecasts..."):

                response = requests.get(
                    f"{API_URL}/forecast",
                    params={"horizon": horizon},
                    timeout=60
                )

                response.raise_for_status()
                result = response.json()

            forecast_df = pd.DataFrame(result["forecast"])

            forecast_df = forecast_df.rename(columns={
                "date": "Date",
                "transaction_volume": "TransactionVolume",
                "revenue": "Revenue"
            })

            forecast_df["Date"] = pd.to_datetime(forecast_df["Date"])
            forecast_df = forecast_df.set_index("Date")

            st.success(
                f"Generated {horizon}-day forecast successfully."
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Forecast Transactions",
                f"{forecast_df['TransactionVolume'].sum():,.1f}"
            )

            col2.metric(
                "Forecast Revenue",
                f"{forecast_df['Revenue'].sum():,.2f}"
            )

            st.subheader("Forecasted Transaction Volume")
            st.line_chart(forecast_df["TransactionVolume"])

            st.subheader("Forecasted Revenue")
            st.line_chart(forecast_df["Revenue"])

            st.subheader("Forecast Details")

            st.dataframe(
                forecast_df.reset_index(),
                use_container_width=True
            )

            csv = forecast_df.reset_index().to_csv(index=False)

            st.download_button(
                "Download Forecast CSV",
                data=csv,
                file_name="transaction_forecast.csv",
                mime="text/csv"
            )

        except requests.RequestException as error:
            st.error(f"Forecast API request failed: {error}")

        except (KeyError, ValueError) as error:
            st.error(f"Unexpected forecast response: {error}")


# --------------------------------------------------
# ANOMALY DETECTION PAGE
# --------------------------------------------------

elif page == "Anomaly Detection":

    st.title("Anomaly Detection")
    st.caption("Identify unusual deviations from expected business activity.")

    target = st.selectbox(
        "Select Forecast Target",
        ["Revenue", "TransactionVolume"]
    )

    actual = st.number_input(
        "Actual Value",
        min_value=0.0,
        value=60000.0,
        step=100.0
    )

    predicted = st.number_input(
        "Predicted Value",
        min_value=0.0,
        value=58000.0,
        step=100.0
    )

    if st.button("Detect Anomaly", type="primary"):

        try:
            with st.spinner("Analyzing observation..."):

                response = requests.post(
                    f"{API_URL}/detect-anomaly",
                    json={
                        "target": target,
                        "actual": actual,
                        "predicted": predicted
                    },
                    timeout=10
                )

                response.raise_for_status()
                result = response.json()

            st.subheader("Detection Result")

            if result["is_anomaly"]:
                st.error("Anomaly Detected")
            else:
                st.success("No Anomaly Detected")

            col1, col2, col3 = st.columns(3)

            col1.metric("Residual", f"{result['residual']:,.2f}")
            col2.metric("Modified Z-score", result["modified_z_score"])
            col3.metric("Threshold", result["threshold"])

            st.write("**Target:**", result["target"])
            st.write("**Actual Value:**", f"{result['actual']:,.2f}")
            st.write("**Predicted Value:**", f"{result['predicted']:,.2f}")
            st.write("**Calibration Model:**", result["calibration_model"])

            st.info(
                "An anomaly indicates unusual business activity. "
                "It does not establish fraud."
            )

        except requests.RequestException as error:
            st.error(f"Anomaly API request failed: {error}")

        except (KeyError, ValueError) as error:
            st.error(f"Unexpected anomaly response: {error}")




# --------------------------------------------------
# MODEL INFORMATION PAGE
# --------------------------------------------------

elif page == "Model Information":

    st.title("Model Information")
    st.caption("Training configuration, evaluation metrics and anomaly calibration.")

    st.subheader("Forecasting Configuration")

    col1, col2 = st.columns(2)

    col1.metric("Model Type", model_info["model_type"])
    col2.metric("Training Observations", model_info["training_observations"])

    st.write("**Forecasting Method:**", model_info["forecasting_method"])
    st.write("**Training Start:**", model_info["training_start"])
    st.write("**Training End:**", model_info["training_end"])

    st.subheader("Selected Forecasting Models")

    st.write("- Transaction Volume: Regularized XGBoost")
    st.write("- Revenue: XGBoost")

    st.subheader("Test Evaluation Metrics")

    metrics_df = pd.DataFrame(model_info["test_metrics"]).T
    metrics_df.index.name = "Target"

    st.dataframe(metrics_df, use_container_width=True)

    st.divider()

    st.subheader("Anomaly Detection Configuration")

    try:
        with open(ARTIFACT_DIR / "anomaly_config.json", "r") as file:
            anomaly_config = json.load(file)

        st.write("**Method:**", anomaly_config["method"])
        st.write("**Modified Z-score Threshold:**", anomaly_config["modified_z_threshold"])
        st.write("**Calibration Source:**", anomaly_config["calibration_source"])

        calibration_df = pd.DataFrame(anomaly_config["targets"]).T
        calibration_df.index.name = "Target"

        st.dataframe(calibration_df, use_container_width=True)

    except (FileNotFoundError, KeyError, json.JSONDecodeError) as error:
        st.error(f"Unable to load anomaly configuration: {error}")

    st.divider()

    st.subheader("Model Limitations")

    st.markdown("""
    - Forecast accuracy depends on historical patterns.
    - Recursive predictions can accumulate errors over longer horizons.
    - Anomaly detection identifies statistical deviations, not confirmed fraud.
    - The models were trained on historical retail transaction data.
    """)
