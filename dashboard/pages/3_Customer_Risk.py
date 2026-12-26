import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from api_client import call_api, fmt_currency, fmt_pct, render_sidebar_status

st.set_page_config(
    page_title="InvoiceIQ | Customer Risk",
    page_icon="🏢",
    layout="wide",
)

render_sidebar_status()

st.title("Customer Risk Intelligence")
st.caption("Ranked accounts by composite risk score, outstanding exposure, and historical delay behavior.")

# Filters
f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
with f1:
    risk_tier = st.selectbox(
        "Filter by Risk Tier",
        options=["ALL", "HIGH", "MEDIUM", "LOW"],
        help="Calls /customers/risk with the selected risk_category parameter.",
    )
with f2:
    limit = st.slider(
        "Max Customers to Fetch",
        min_value=5,
        max_value=200,
        value=25,
        step=5,
        help="Controls the API limit query parameter (1–200).",
    )
with f3:
    search_text = st.text_input(
        "Search Customer Name or ID",
        placeholder="Type a name or CUST-ID to filter...",
        help="Filters the returned table locally. Test a non-matching term to verify empty-state handling.",
    ).strip()

params = {"limit": limit}
if risk_tier != "ALL":
    params["risk_category"] = risk_tier

with st.spinner("Fetching customer risk table from FastAPI..."):
    data, err = call_api("/customers/risk", params=params)

if err:
    st.error(err)
    st.stop()

df = pd.DataFrame(data.get("customers", []))

if not df.empty and search_text:
    mask = df["customer_name"].str.contains(search_text, case=False, na=False) | df[
        "customer_id"
    ].str.contains(search_text, case=False, na=False)
    df = df[mask]

if df.empty:
    st.info("No customers matched the selected risk tier and search criteria. Try broadening your filters.")
    st.stop()

# Summary KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Matching Customers", f"{len(df):,}")
k2.metric("Total Outstanding", fmt_currency(df["outstanding_amount"].sum()))
k3.metric("Avg Risk Score", f"{df['risk_score'].mean():.1f} / 100")
k4.metric("Avg Payment Delay", f"{df['average_delay_days'].mean():.1f} days")

st.divider()

c1, c2 = st.columns(2)
with c1:
    st.subheader("Top Accounts by Outstanding Exposure")
    top_exp = df.sort_values("outstanding_amount", ascending=False).head(10)
    fig_bar = px.bar(
        top_exp,
        x="outstanding_amount",
        y="customer_name",
        color="risk_category",
        orientation="h",
        color_discrete_map={"HIGH": "#e74c3c", "MEDIUM": "#f39c12", "LOW": "#2ecc71"},
        labels={"outstanding_amount": "Outstanding ($)", "customer_name": "Customer"},
    )
    fig_bar.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_bar)

with c2:
    st.subheader("Risk Score vs. Average Delay")
    fig_scatter = px.scatter(
        df,
        x="average_delay_days",
        y="risk_score",
        size="outstanding_amount",
        color="risk_category",
        hover_name="customer_name",
        hover_data=["customer_id", "total_invoices", "outstanding_amount"],
        color_discrete_map={"HIGH": "#e74c3c", "MEDIUM": "#f39c12", "LOW": "#2ecc71"},
        labels={"average_delay_days": "Average Delay (Days)", "risk_score": "Risk Score (0–100)"},
    )
    st.plotly_chart(fig_scatter)

st.divider()
st.subheader("Customer Risk Directory")

display_df = df.copy()
display_df["outstanding_amount"] = display_df["outstanding_amount"].map(fmt_currency)
display_df["late_payment_pct"] = display_df["late_payment_pct"].map(fmt_pct)
display_df["risk_score"] = display_df["risk_score"].map(lambda x: f"{x:.1f}")
display_df["average_delay_days"] = display_df["average_delay_days"].map(lambda x: f"{x:.1f}")
display_df.columns = [
    "Customer ID",
    "Customer Name",
    "Total Invoices",
    "Risk Score",
    "Risk Tier",
    "Outstanding",
    "Avg Delay (Days)",
    "Late Payment %",
]
st.dataframe(display_df, hide_index=True)

st.download_button(
    label="Download Filtered Risk Table (CSV)",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="invoiceiq_customer_risk.csv",
    mime="text/csv",
)