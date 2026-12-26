import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from api_client import call_api, fmt_currency, render_sidebar_status

st.set_page_config(
    page_title="InvoiceIQ | Cashflow Forecast",
    page_icon="💵",
    layout="wide",
)

render_sidebar_status()

st.title("Cashflow Scenario Forecast")
st.caption("Compare Best Case, Expected Collection, and Worst Case inflows across 30, 60, and 90-day windows.")

col_a, col_b = st.columns([1, 1.5])
with col_a:
    selected_horizon = st.selectbox(
        "Primary Forecast Horizon",
        options=[30, 60, 90],
        index=0,
        format_func=lambda d: f"{d} Days",
        help="Calls GET /cashflow?horizon_days=30|60|90.",
    )
with col_b:
    as_of_input = st.text_input(
        "Optional Reference Date (YYYY-MM-DD)",
        value="",
        placeholder="Leave blank for dataset default, e.g., 2025-01-15",
        help="Test an invalid date format like '2025/99/99' to verify graceful API 422 validation.",
    ).strip()

base_params = {}
if as_of_input:
    base_params["as_of_date"] = as_of_input

with st.spinner("Fetching 30, 60, and 90-day live cashflow forecasts..."):
    selected_data, err = call_api(
        "/cashflow", params={"horizon_days": selected_horizon, **base_params}
    )
    if err:
        st.error(err)
        st.stop()

    all_rows = []
    for h in (30, 60, 90):
        h_data, h_err = call_api("/cashflow", params={"horizon_days": h, **base_params})
        if not h_err and h_data:
            all_rows.append(h_data["forecast"])

fc = selected_data["forecast"]

if fc["invoice_count"] == 0:
    st.info(
        f"No unpaid invoices fall within the {selected_horizon}-day window starting {fc['as_of_date']}."
    )

# Primary KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Invoices in Window", f"{fc['invoice_count']:,}", help=f"Reference date: {fc['as_of_date']}")
k2.metric("Best Case", fmt_currency(fc["best_case"]))
k3.metric("Expected Collection", fmt_currency(fc["expected_collection"]))
k4.metric(
    "Worst Case",
    fmt_currency(fc["worst_case"]),
    delta=fmt_currency(fc["worst_case"] - fc["best_case"]),
    delta_color="inverse",
    help="Downside risk relative to Best Case.",
)

st.divider()

if all_rows:
    comp_df = pd.DataFrame(all_rows)
    melted = comp_df.melt(
        id_vars=["horizon_days", "invoice_count", "as_of_date"],
        value_vars=["best_case", "expected_collection", "worst_case"],
        var_name="Scenario",
        value_name="Amount",
    )
    label_map = {
        "best_case": "Best Case",
        "expected_collection": "Expected Collection",
        "worst_case": "Worst Case",
    }
    melted["Scenario"] = melted["Scenario"].map(label_map)
    melted["Window"] = melted["horizon_days"].map(lambda d: f"{d} Days")

    st.subheader("30 / 60 / 90-Day Scenario Comparison")
    fig = px.bar(
        melted,
        x="Window",
        y="Amount",
        color="Scenario",
        barmode="group",
        text_auto=",.0f",
        color_discrete_map={
            "Best Case": "#2ecc71",
            "Expected Collection": "#3498db",
            "Worst Case": "#e74c3c",
        },
        labels={"Amount": "Projected Inflow (USD)"},
    )
    st.plotly_chart(fig)

    st.subheader("Forecast Breakdown Table")
    table_df = comp_df[
        ["horizon_days", "as_of_date", "invoice_count", "best_case", "expected_collection", "worst_case"]
    ].copy()
    for col in ["best_case", "expected_collection", "worst_case"]:
        table_df[col] = table_df[col].map(fmt_currency)
    table_df.columns = [
        "Horizon (Days)",
        "As-Of Date",
        "Invoices",
        "Best Case",
        "Expected Collection",
        "Worst Case",
    ]
    st.dataframe(table_df, hide_index=True)