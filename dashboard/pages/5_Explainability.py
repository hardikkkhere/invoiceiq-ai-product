import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from api_client import call_api, fmt_pct, render_sidebar_status, risk_badge

st.set_page_config(
    page_title="InvoiceIQ | Explainability",
    page_icon="🧠",
    layout="wide",
)

render_sidebar_status()

st.title("Explainable AI (SHAP) Inspector")
st.caption("Inspect exactly which features increased or decreased an invoice's late-payment risk.")

if "explain_invoice_id" not in st.session_state:
    st.session_state["explain_invoice_id"] = "INV-002500001"

c1, c2, c3, c4 = st.columns(4)
if c1.button("Explain INV-002500001"):
    st.session_state["explain_invoice_id"] = "INV-002500001"
if c2.button("Explain INV-002500002"):
    st.session_state["explain_invoice_id"] = "INV-002500002"
if c3.button("Explain INV-002500003"):
    st.session_state["explain_invoice_id"] = "INV-002500003"
if c4.button("Test Unknown ID"):
    st.session_state["explain_invoice_id"] = "UNKNOWN-000"

with st.form("explain_form"):
    invoice_id = st.text_input(
        "Invoice ID or Invoice Number",
        value=st.session_state["explain_invoice_id"],
        placeholder="e.g., INV-002500001",
        help="Calls GET /explain/{invoice_id} for live SHAP feature attributions.",
    )
    run_btn = st.form_submit_button("Explain Prediction", type="primary")

query_id = invoice_id.strip()

if run_btn or query_id:
    if not query_id:
        st.warning("Please enter an Invoice ID to inspect SHAP explanations.")
        st.stop()

    with st.spinner(f"Computing SHAP feature contributions for {query_id}..."):
        exp, err = call_api(f"/explain/{query_id}")

    if err:
        st.error(err)
        st.stop()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Invoice Number", exp["invoice_number"])
    k2.metric("Delay Risk", risk_badge(exp["delay_risk"]))
    k3.metric("Late Probability", fmt_pct(exp["prediction_probability"], is_ratio=True))
    k4.metric("Expected Payment Date", exp["expected_payment_date"])

    st.divider()

    contrib_df = pd.DataFrame(exp.get("feature_contributions", []))

    left, right = st.columns([1.3, 1])

    with left:
        st.subheader("Per-Feature SHAP Impact")
        if contrib_df.empty:
            st.info("No feature contributions were returned for this invoice.")
        else:
            contrib_df["Direction"] = contrib_df["shap_impact"].apply(
                lambda x: "Increases Risk (+)" if x >= 0 else "Reduces Risk (-)"
            )
            contrib_df = contrib_df.sort_values("shap_impact", key=abs, ascending=True)
            fig = px.bar(
                contrib_df,
                x="shap_impact",
                y="feature",
                color="Direction",
                orientation="h",
                hover_data=["value", "reason"],
                color_discrete_map={
                    "Increases Risk (+)": "#e74c3c",
                    "Reduces Risk (-)": "#2ecc71",
                },
                labels={"shap_impact": "SHAP Impact on Late-Payment Log-Odds", "feature": "Feature"},
            )
            fig.add_vline(x=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig)

    with right:
        st.subheader("Plain-Language Summary")
        for idx, reason in enumerate(exp.get("top_reasons", []), start=1):
            st.markdown(f"**{idx}.** {reason}")

    st.divider()
    st.subheader("Detailed Feature Attribution Table")
    if not contrib_df.empty:
        table_df = contrib_df[["feature", "value", "shap_impact", "reason"]].copy()
        table_df["shap_impact"] = table_df["shap_impact"].map(lambda x: f"{x:+.4f}")
        table_df.columns = ["Feature", "Input Value", "SHAP Impact", "Explanation"]
        st.dataframe(table_df, hide_index=True)