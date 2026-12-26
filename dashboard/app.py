import pandas as pd
import plotly.express as px
import streamlit as st

from api_client import call_api, fmt_currency, render_sidebar_status

st.set_page_config(
    page_title="InvoiceIQ | Overview",
    page_icon="📊",
    layout="wide",
)

health = render_sidebar_status()

st.title("InvoiceIQ — Executive Overview")
st.caption("Live accounts receivable risk monitoring, late-payment predictions, and cashflow forecasts.")

if not health:
    st.warning("Connect the FastAPI backend to load live portfolio KPIs.")
    st.stop()

horizon = st.segmented_control(
    "Cashflow Horizon (Days)",
    options=[30, 60, 90],
    default=30,
    help="Select the collection window pulled live from the /cashflow endpoint.",
)
if horizon is None:
    horizon = 30

with st.spinner("Loading live portfolio metrics from FastAPI..."):
    cf_data, cf_err = call_api("/cashflow", params={"horizon_days": horizon})
    cust_data, cust_err = call_api("/customers/risk", params={"limit": 200})

if cf_err:
    st.error(cf_err)
if cust_err:
    st.error(cust_err)
if cf_err or cust_err:
    st.stop()

fc = cf_data["forecast"]
customers_df = pd.DataFrame(cust_data["customers"])

# Top KPI row
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Records Indexed",
    f"{health['records_loaded']:,}",
    help="Total invoices loaded into the live FastAPI prediction pipeline.",
)
k2.metric(
    f"Expected Inflow ({horizon}d)",
    fmt_currency(fc["expected_collection"]),
    help="Probability-weighted expected cash collection for the selected window.",
)
k3.metric(
    "Worst-Case Collection",
    fmt_currency(fc["worst_case"]),
    delta=fmt_currency(fc["worst_case"] - fc["expected_collection"]),
    delta_color="inverse",
    help="Conservative collection estimate if late-risk invoices slip.",
)
high_risk_count = (
    int((customers_df["risk_category"] == "HIGH").sum()) if not customers_df.empty else 0
)
k4.metric(
    "High-Risk Customers",
    f"{high_risk_count:,}",
    help="Customers with a composite risk score of 70 or higher (out of top 200).",
)

st.divider()

col_left, col_right = st.columns(2)

with col_left:
    st.subheader(f"{horizon}-Day Cashflow Scenarios")
    scenario_df = pd.DataFrame(
        {
            "Scenario": ["Best Case", "Expected Collection", "Worst Case"],
            "Amount": [fc["best_case"], fc["expected_collection"], fc["worst_case"]],
        }
    )
    fig_cf = px.bar(
        scenario_df,
        x="Scenario",
        y="Amount",
        color="Scenario",
        text_auto=",.0f",
        color_discrete_map={
            "Best Case": "#2ecc71",
            "Expected Collection": "#3498db",
            "Worst Case": "#e74c3c",
        },
    )
    fig_cf.update_layout(showlegend=False, yaxis_title="Amount (USD)", xaxis_title="")
    st.plotly_chart(fig_cf)
    st.caption(
        f"As of **{fc['as_of_date']}** across **{fc['invoice_count']:,}** open invoices in window."
    )

with col_right:
    st.subheader("Customer Risk Distribution")
    if customers_df.empty:
        st.info("No customer risk records returned by the API.")
    else:
        tier_counts = (
            customers_df["risk_category"]
            .value_counts()
            .reindex(["HIGH", "MEDIUM", "LOW"], fill_value=0)
            .reset_index()
        )
        tier_counts.columns = ["Risk Category", "Customers"]
        fig_risk = px.pie(
            tier_counts,
            names="Risk Category",
            values="Customers",
            hole=0.45,
            color="Risk Category",
            color_discrete_map={"HIGH": "#e74c3c", "MEDIUM": "#f39c12", "LOW": "#2ecc71"},
        )
        st.plotly_chart(fig_risk)

st.divider()
st.subheader("Top 5 Highest-Risk Accounts")
if customers_df.empty:
    st.info("No customer accounts available.")
else:
    top5 = customers_df.head(5)[
        [
            "customer_id",
            "customer_name",
            "risk_category",
            "risk_score",
            "outstanding_amount",
            "average_delay_days",
        ]
    ].copy()
    top5.columns = [
        "Customer ID",
        "Customer Name",
        "Risk Tier",
        "Risk Score",
        "Outstanding ($)",
        "Avg Delay (Days)",
    ]
    st.dataframe(top5, hide_index=True)