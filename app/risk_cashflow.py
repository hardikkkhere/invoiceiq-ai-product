import numpy as np
import pandas as pd

RISK_THRESHOLDS = {
    "LOW_MAX": 39.99,
    "MEDIUM_MAX": 69.99,
    "DELAY_CAP_DAYS": 60.0,
    "PROB_WEIGHT": 0.60,
    "DELAY_WEIGHT": 0.40,
}


def ensure_is_paid(df: pd.DataFrame) -> pd.DataFrame:
    """Derive binary is_paid (1=Paid, 0=Unpaid/Overdue/Pending) if not already present."""
    data = df.copy()
    if "is_paid" not in data.columns:
        if "payment_status" in data.columns:
            data["is_paid"] = (
                data["payment_status"].astype(str).str.strip().str.lower() == "paid"
            ).astype(int)
        else:
            data["is_paid"] = 0
    return data


def _amount_col(df: pd.DataFrame) -> str:
    return "invoice_amount" if "invoice_amount" in df.columns else "total_amount"


def score_invoices(df: pd.DataFrame) -> pd.DataFrame:
    """Compute composite 0-100 invoice risk score and LOW/MEDIUM/HIGH tier."""
    data = ensure_is_paid(df)
    norm_delay = (
        np.clip(data["expected_delay"], 0, RISK_THRESHOLDS["DELAY_CAP_DAYS"])
        / RISK_THRESHOLDS["DELAY_CAP_DAYS"]
    )
    data["invoice_risk_score"] = (
        100.0
        * (
            RISK_THRESHOLDS["PROB_WEIGHT"] * data["late_prob"]
            + RISK_THRESHOLDS["DELAY_WEIGHT"] * norm_delay
        )
    ).round(2)

    conditions = [
        data["invoice_risk_score"] <= RISK_THRESHOLDS["LOW_MAX"],
        data["invoice_risk_score"] <= RISK_THRESHOLDS["MEDIUM_MAX"],
    ]
    data["risk_category"] = np.select(conditions, ["LOW", "MEDIUM"], default="HIGH")
    return data


def build_customer_risk_table(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate invoice risk, outstanding balance, average delay, and late % per customer."""
    data = ensure_is_paid(df)
    amt_col = _amount_col(data)

    # If the loaded dataset has unpaid invoices, use unpaid balance; otherwise use total exposure
    has_unpaid = (data["is_paid"] == 0).any()
    if has_unpaid:
        data["unpaid_amount"] = np.where(data["is_paid"] == 0, data[amt_col], 0.0)
    else:
        data["unpaid_amount"] = data[amt_col]

    if "customer_name" in data.columns:
        data["customer_label"] = data["customer_name"].fillna(data["customer_id"].astype(str))
    else:
        data["customer_label"] = data["customer_id"].astype(str)

    # Use actual late label if it contains positive cases; otherwise predicted late flag (threshold 0.35)
    if "is_paid_late" in data.columns and data["is_paid_late"].sum() > 0:
        late_col = "is_paid_late"
    elif "is_late" in data.columns and data["is_late"].sum() > 0:
        late_col = "is_late"
    else:
        late_col = "_pred_late"
        data[late_col] = (data["late_prob"] >= 0.35).astype(int)

    cust = (
        data.groupby(["customer_id", "customer_label"], as_index=False)
        .agg(
            Risk_Score=("invoice_risk_score", "mean"),
            Outstanding=("unpaid_amount", "sum"),
            Average_Delay=("expected_delay", "mean"),
            Late_Payment_Pct=(late_col, lambda x: x.mean() * 100.0),
            Total_Invoices=("invoice_id", "count"),
        )
        .sort_values("Risk_Score", ascending=False)
    )
    return cust


def forecast_cash_flow(
    df: pd.DataFrame, as_of_date: str | None = None, horizons=(30, 60, 90)
) -> pd.DataFrame:
    """Generate 30/60/90-day Best Case, Expected Collection, and Worst Case scenarios."""
    data = ensure_is_paid(df)
    amt_col = _amount_col(data)
    data["expected_payment_date"] = pd.to_datetime(
        data["expected_payment_date"], errors="coerce"
    )
    unpaid = data[data["is_paid"] == 0].copy()
    scope = unpaid if not unpaid.empty else data.copy()

    if as_of_date is None:
        ref_series = scope["expected_payment_date"].dropna()
        as_of = ref_series.min() if not ref_series.empty else pd.Timestamp.today().normalize()
    else:
        as_of = pd.to_datetime(as_of_date)

    rows = []
    for h in horizons:
        cutoff = as_of + pd.Timedelta(days=int(h))
        w = scope[
            (scope["expected_payment_date"] >= as_of)
            & (scope["expected_payment_date"] <= cutoff)
        ]
        rows.append(
            {
                "horizon_days": int(h),
                "as_of_date": as_of.strftime("%Y-%m-%d"),
                "invoice_count": int(len(w)),
                "best_case": round(float(w[amt_col].sum()), 2),
                "expected_collection": round(
                    float((w[amt_col] * (1.0 - 0.5 * w["late_prob"])).sum()), 2
                ),
                "worst_case": round(
                    float((w[amt_col] * (1.0 - w["late_prob"])).sum()), 2
                ),
            }
        )
    return pd.DataFrame(rows)
