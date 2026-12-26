from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from app.compat import safe_load_joblib
from app.explainer import (
    InvoiceShapExplainer,
    fallback_reasons,
    get_model_feature_names,
)
from app.risk_cashflow import (
    build_customer_risk_table,
    ensure_is_paid,
    forecast_cash_flow,
    score_invoices,
)
from app.schemas import (
    CashflowResponse,
    CashflowScenario,
    CustomerRiskItem,
    CustomerRiskResponse,
    ExplainResponse,
    FeatureContribution,
    HealthResponse,
    InvoicePredictionResponse,
)

app = FastAPI(
    title="InvoiceIQ — Explainable AI & Cashflow API",
    description=(
        "Orvians Technologies Week 7 API serving late-payment predictions, "
        "customer risk scores, 30/60/90-day cashflow scenarios, and SHAP explanations."
    ),
    version="1.0.0",
)

DATA_DIR = Path("data")
MODELS_DIR = Path("models")


def _load_dataset() -> pd.DataFrame:
    for candidate in [
        DATA_DIR / "predictions_dataset.csv",
        DATA_DIR / "test.parquet",
        DATA_DIR / "cleaned_invoices_sample.csv",
        Path("cleaned_invoices_sample.csv"),
    ]:
        if candidate.exists():
            if candidate.suffix == ".parquet":
                df = pd.read_parquet(candidate)
            else:
                df = pd.read_csv(candidate, nrows=25000)
            break
    else:
        df = pd.DataFrame(
            [
                {
                    "invoice_id": "2500001",
                    "invoice_number": "INV-002500001",
                    "invoice_date": "2025-12-01",
                    "due_date": "2025-12-16",
                    "customer_id": "CUST-033946",
                    "customer_name": "James Chen",
                    "customer_segment": "Enterprise",
                    "country": "Singapore",
                    "currency": "USD",
                    "invoice_amount": 66614.93,
                    "payment_terms": 15,
                    "is_paid": 0,
                    "late_prob": 0.78,
                    "expected_delay": 21.0,
                },
                {
                    "invoice_id": "2500002",
                    "invoice_number": "INV-002500002",
                    "invoice_date": "2025-01-04",
                    "due_date": "2025-02-03",
                    "customer_id": "CUST-037116",
                    "customer_name": "Diya Sharma",
                    "customer_segment": "Mid-Market",
                    "country": "UK",
                    "currency": "INR",
                    "invoice_amount": 56392.01,
                    "payment_terms": 30,
                    "is_paid": 0,
                    "late_prob": 0.56,
                    "expected_delay": 14.0,
                },
                {
                    "invoice_id": "2500003",
                    "invoice_number": "INV-002500003",
                    "invoice_date": "2025-07-07",
                    "due_date": "2025-08-06",
                    "customer_id": "CUST-027731",
                    "customer_name": "Reyansh Nair",
                    "customer_segment": "SMB",
                    "country": "UK",
                    "currency": "GBP",
                    "invoice_amount": 20879.49,
                    "payment_terms": 30,
                    "is_paid": 1,
                    "late_prob": 0.18,
                    "expected_delay": 2.0,
                },
            ]
        )

    # Normalize standard InvoiceIQ columns
    df["invoice_id"] = df["invoice_id"].astype(str)
    if "invoice_number" not in df.columns:
        df["invoice_number"] = df["invoice_id"]
    df["invoice_number"] = df["invoice_number"].astype(str)

    if "invoice_amount" not in df.columns and "total_amount" in df.columns:
        df["invoice_amount"] = df["total_amount"]
    if "total_amount" not in df.columns and "invoice_amount" in df.columns:
        df["total_amount"] = df["invoice_amount"]
    if "country" not in df.columns and "customer_country" in df.columns:
        df["country"] = df["customer_country"]
    if "country" not in df.columns:
        df["country"] = "Unknown"
    if "currency" not in df.columns:
        df["currency"] = "USD"
    if "customer_name" not in df.columns:
        df["customer_name"] = df["customer_id"].astype(str)
    if "customer_segment" not in df.columns:
        df["customer_segment"] = "SMB"
    if "payment_terms" not in df.columns:
        inv_dt = pd.to_datetime(df["invoice_date"], errors="coerce")
        due_dt = pd.to_datetime(df["due_date"], errors="coerce")
        df["payment_terms"] = (due_dt - inv_dt).dt.days.fillna(30).astype(int)

    df = ensure_is_paid(df)
    return df


def _initialize_pipeline():
    df = _load_dataset()
    clf_path = MODELS_DIR / "late_payment_model_pipeline.joblib"
    reg_path = MODELS_DIR / "delay_prediction_pipeline.joblib"

    clf_model = safe_load_joblib(clf_path) if clf_path.exists() else None
    reg_model = safe_load_joblib(reg_path) if reg_path.exists() else None
    shap_explainer = None

    if clf_model is not None:
        clf_cols = get_model_feature_names(clf_model)
        if clf_cols and set(clf_cols).issubset(df.columns):
            if "late_prob" not in df.columns:
                try:
                    df["late_prob"] = clf_model.predict_proba(df[clf_cols])[:, 1]
                except Exception:
                    pass
            try:
                shap_explainer = InvoiceShapExplainer(clf_model, df, clf_cols)
            except Exception:
                shap_explainer = None

    if reg_model is not None and "expected_delay" not in df.columns:
        reg_cols = get_model_feature_names(reg_model)
        if reg_cols and set(reg_cols).issubset(df.columns):
            try:
                df["expected_delay"] = np.clip(reg_model.predict(df[reg_cols]), 0, 60)
            except Exception:
                pass

    if "late_prob" not in df.columns:
        df["late_prob"] = 0.35
    if "expected_delay" not in df.columns:
        df["expected_delay"] = 10.0

    due_dt = pd.to_datetime(df["due_date"], errors="coerce")
    df["expected_payment_date"] = (
        due_dt + pd.to_timedelta(df["expected_delay"].round().astype(int), unit="D")
    ).dt.strftime("%Y-%m-%d")

    df = score_invoices(df)
    return df, shap_explainer


DATA, SHAP_EXPLAINER = _initialize_pipeline()


def _get_invoice_row(invoice_id: str) -> pd.DataFrame:
    """Lookup by either invoice_id (e.g., 2500001) or invoice_number (e.g., INV-002500001)."""
    key = invoice_id.strip()
    matches = DATA[(DATA["invoice_id"] == key) | (DATA["invoice_number"] == key)]
    if matches.empty:
        sample_id = str(DATA.iloc[0]["invoice_number"])
        raise HTTPException(
            status_code=404,
            detail=f"Invoice '{invoice_id}' was not found. Try a valid ID such as '{sample_id}'.",
        )
    return matches.iloc[[0]]


def _explain_invoice_df(row_df: pd.DataFrame, top_n: int = 4) -> list[dict]:
    if SHAP_EXPLAINER is not None:
        return SHAP_EXPLAINER.explain_row(row_df, top_n=top_n)
    return fallback_reasons(row_df.iloc[0], top_n=top_n)


# --- Endpoints required by Week 7 Brief ---

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    return HealthResponse(
        status="ok",
        records_loaded=len(DATA),
        shap_model_loaded=SHAP_EXPLAINER is not None,
    )


@app.get(
    "/invoice/{invoice_id}",
    response_model=InvoicePredictionResponse,
    tags=["Invoices"],
)
def get_invoice(invoice_id: str):
    row_df = _get_invoice_row(invoice_id)
    row = row_df.iloc[0]
    reasons = _explain_invoice_df(row_df, top_n=4)

    terms_val = row["payment_terms"]
    if isinstance(terms_val, (int, float, np.number)):
        terms_val = int(round(float(terms_val)))
    else:
        terms_val = str(terms_val)

    return InvoicePredictionResponse(
        invoice_id=str(row["invoice_id"]),
        invoice_number=str(row["invoice_number"]),
        customer_id=str(row["customer_id"]),
        customer_name=str(row["customer_name"]),
        customer_segment=str(row["customer_segment"]),
        country=str(row["country"]),
        currency=str(row["currency"]),
        invoice_amount=round(float(row["invoice_amount"]), 2),
        payment_terms=terms_val,
        due_date=str(row["due_date"])[:10],
        prediction_probability=round(float(row["late_prob"]), 4),
        expected_delay_days=round(float(row["expected_delay"]), 2),
        invoice_risk_score=round(float(row["invoice_risk_score"]), 2),
        delay_risk=str(row["risk_category"]),
        expected_payment_date=str(row["expected_payment_date"])[:10],
        top_reasons=[r["reason"] for r in reasons],
    )


@app.get("/customers/risk", response_model=CustomerRiskResponse, tags=["Customers"])
def get_customers_risk(
    risk_category: Optional[Literal["LOW", "MEDIUM", "HIGH"]] = Query(
        default=None, description="Optional filter: LOW, MEDIUM, or HIGH"
    ),
    limit: int = Query(default=20, ge=1, le=200),
):
    table = build_customer_risk_table(DATA)
    items = []
    for _, r in table.iterrows():
        score = round(float(r["Risk_Score"]), 2)
        cat = "LOW" if score <= 39.99 else ("MEDIUM" if score <= 69.99 else "HIGH")
        if risk_category and cat != risk_category:
            continue
        items.append(
            CustomerRiskItem(
                customer_id=str(r["customer_id"]),
                customer_name=str(r["customer_label"]),
                total_invoices=int(r["Total_Invoices"]),
                risk_score=score,
                risk_category=cat,
                outstanding_amount=round(float(r["Outstanding"]), 2),
                average_delay_days=round(float(r["Average_Delay"]), 2),
                late_payment_pct=round(float(r["Late_Payment_Pct"]), 2),
            )
        )
    items = items[:limit]
    return CustomerRiskResponse(count=len(items), customers=items)


@app.get("/cashflow", response_model=CashflowResponse, tags=["Cashflow"])
def get_cashflow(
    horizon_days: int = Query(
        default=30, description="Forecast window in days (30, 60, or 90)"
    ),
    as_of_date: Optional[str] = Query(
        default=None, description="Optional YYYY-MM-DD reference date"
    ),
):
    if horizon_days not in {30, 60, 90}:
        raise HTTPException(status_code=422, detail="horizon_days must be 30, 60, or 90.")

    if as_of_date:
        try:
            pd.to_datetime(as_of_date, format="%Y-%m-%d")
        except ValueError:
            raise HTTPException(
                status_code=422,
                detail="as_of_date must be formatted as YYYY-MM-DD (e.g., 2025-01-15).",
            )

    fc = forecast_cash_flow(DATA, as_of_date=as_of_date, horizons=(horizon_days,))
    row = fc.iloc[0].to_dict()
    return CashflowResponse(
        selected_horizon_days=horizon_days,
        forecast=CashflowScenario(**row),
    )


@app.get(
    "/explain/{invoice_id}",
    response_model=ExplainResponse,
    tags=["Explainability"],
)
def explain_invoice(invoice_id: str):
    row_df = _get_invoice_row(invoice_id)
    row = row_df.iloc[0]
    contributions = _explain_invoice_df(row_df, top_n=4)

    return ExplainResponse(
        invoice_id=str(row["invoice_id"]),
        invoice_number=str(row["invoice_number"]),
        prediction_probability=round(float(row["late_prob"]), 4),
        delay_risk=str(row["risk_category"]),
        expected_payment_date=str(row["expected_payment_date"])[:10],
        top_reasons=[c["reason"] for c in contributions],
        feature_contributions=[FeatureContribution(**c) for c in contributions],
    )
