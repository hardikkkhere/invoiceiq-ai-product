import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from api_client import call_api, fmt_currency, fmt_pct, render_sidebar_status, risk_badge

st.set_page_config(
    page_title="InvoiceIQ | Invoice Lookup",
    page_icon="🔍",
    layout="wide",
)

render_sidebar_status()

st.title("Invoice Payment Predictor")
st.caption("Look up any Invoice ID or Invoice Number to fetch live late-payment risk and delay forecasts.")

if "lookup_invoice_id" not in st.session_state:
    st.session_state["lookup_invoice_id"] = "INV-002500001"

st.markdown("**Quick sample IDs** (or test an invalid ID to verify edge-case handling):")
b1, b2, b3, b4 = st.columns(4)
if b1.button("INV-002500001"):
    st.session_state["lookup_invoice_id"] = "INV-002500001"
if b2.button("INV-002500002"):
    st.session_state["lookup_invoice_id"] = "INV-002500002"
if b3.button("INV-002500003"):
    st.session_state["lookup_invoice_id"] = "INV-002500003"
if b4.button("Test Invalid ID"):
    st.session_state["lookup_invoice_id"] = "INV-INVALID-999"

with st.form("invoice_lookup_form"):
    invoice_id = st.text_input(
        "Invoice ID or Invoice Number",
        value=st.session_state["lookup_invoice_id"],
        placeholder="e.g., INV-002500001 or 2500001",
        help="Accepts either invoice_id or invoice_number from the dataset.",
    )
    submitted = st.form_submit_button("Run Live Prediction", type="primary")

query_id = invoice_id.strip()

if submitted or query_id:
    if not query_id:
        st.warning("Please enter an Invoice ID or Invoice Number before predicting.")
        st.stop()

    with st.spinner(f"Fetching live prediction for {query_id}..."):
        data, err = call_api(f"/invoice/{query_id}")

    if err:
        st.error(err)
        st.stop()

    st.success(f"Prediction loaded for **{data['invoice_number']}** (`{data['invoice_id']}`)")

    # Prediction KPIs
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Delay Risk Tier",
        risk_badge(data["delay_risk"]),
        help="Risk bucket derived from invoice_risk_score.",
    )
    m2.metric(
        "Late Payment Probability",
        fmt_pct(data["prediction_probability"], is_ratio=True),
        help="Live probability from the late-payment classification model.",
    )
    m3.metric(
        "Expected Delay",
        f"{data['expected_delay_days']:.1f} days",
        help="Predicted days past due date from the delay regression model.",
    )
    m4.metric(
        "Composite Risk Score",
        f"{data['invoice_risk_score']:.1f} / 100",
        help="Normalized 0–100 priority score for collection teams.",
    )

    st.divider()

    left, right = st.columns(2)
    with left:
        st.subheader("Invoice & Account Details")
        st.markdown(
            f"""
            - **Customer:** {data['customer_name']} (`{data['customer_id']}`)
            - **Segment:** {data['customer_segment']}
            - **Country:** {data['country']}
            - **Invoice Amount:** {fmt_currency(data['invoice_amount'], data['currency'])}
            - **Payment Terms:** Net {data['payment_terms']} days
            - **Original Due Date:** `{data['due_date']}`
            - **Predicted Payment Date:** `{data['expected_payment_date']}`
            """
        )

    with right:
        st.subheader("Key Risk Drivers")
        reasons = data.get("top_reasons", [])
        if not reasons:
            st.info("No explanation reasons returned for this invoice.")
        else:
            for idx, reason in enumerate(reasons, start=1):
                st.markdown(f"{idx}. {reason}")

        st.info("Open **5 Explainability** in the sidebar to view exact SHAP feature bars for this invoice.")