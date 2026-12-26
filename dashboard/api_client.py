import os
from typing import Any, Optional, Tuple

import requests
import streamlit as st

API_BASE_URL = os.getenv("INVOICEIQ_API_URL", "http://127.0.0.1:8000").rstrip("/")


def call_api(
    endpoint: str,
    params: Optional[dict] = None,
    timeout: int = 15,
) -> Tuple[Optional[Any], Optional[str]]:
    """Call a live FastAPI GET endpoint and return (json_data, error_message)."""
    url = f"{API_BASE_URL}{endpoint}"
    try:
        resp = requests.get(url, params=params, timeout=timeout)
        if resp.status_code == 404:
            detail = _extract_detail(resp, "Requested record was not found.")
            return None, detail
        if resp.status_code == 422:
            detail = _extract_detail(resp, "Invalid input parameter. Please check your values.")
            return None, detail

        resp.raise_for_status()
        return resp.json(), None

    except requests.exceptions.ConnectionError:
        return (
            None,
            f"Cannot connect to FastAPI at `{API_BASE_URL}`. "
            "Make sure Terminal 1 is running `uvicorn app.main:app --reload`.",
        )
    except requests.exceptions.Timeout:
        return None, "The FastAPI server took too long to respond. Please try again."
    except requests.exceptions.RequestException as exc:
        return None, f"API request failed: {exc}"


def _extract_detail(resp: requests.Response, fallback: str) -> str:
    try:
        body = resp.json()
        detail = body.get("detail")
        if isinstance(detail, str):
            return detail
        if isinstance(detail, list) and detail:
            return detail[0].get("msg", fallback)
    except Exception:
        pass
    return fallback


def fmt_currency(amount: float, currency: str = "USD") -> str:
    symbols = {"USD": "$", "INR": "₹", "GBP": "£", "EUR": "€", "SGD": "S$"}
    sym = symbols.get(str(currency).upper(), f"{currency} ")
    return f"{sym}{amount:,.2f}"


def fmt_pct(value: float, is_ratio: bool = False) -> str:
    pct = value * 100.0 if is_ratio else (value * 100.0 if 0 < value <= 1.0 else value)
    return f"{pct:.1f}%"


def risk_badge(risk_level: str) -> str:
    level = str(risk_level).upper()
    if level == "HIGH":
        return "🔴 HIGH"
    if level == "MEDIUM":
        return "🟠 MEDIUM"
    return "🟢 LOW"


def render_sidebar_status() -> Optional[dict]:
    """Display live API health status in the sidebar across all 5 pages."""
    with st.sidebar:
        st.markdown("### InvoiceIQ AI")
        st.caption("Accounts Receivable Intelligence")
        health, err = call_api("/health", timeout=5)
        if err:
            st.error("API Offline")
            st.caption("Start FastAPI with `uvicorn app.main:app --reload`.")
            return None
        st.success("API Connected")
        st.caption(
            f"Records loaded: **{health['records_loaded']:,}**\n\n"
            f"SHAP engine: **{'Active' if health['shap_model_loaded'] else 'Fallback'}**"
        )
        return health