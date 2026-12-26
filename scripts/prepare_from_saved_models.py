"""
Score cleaned_invoices_sample.csv using your ACTUAL saved Week 4 & Week 5 models
(models/late_payment_model_pipeline.joblib and models/delay_prediction_pipeline.joblib),
save data/predictions_dataset.csv, and generate all 4 required SHAP plots in docs/.

Usage:
    python scripts/prepare_from_saved_models.py
"""

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.compat import safe_load_joblib
from app.explainer import (
    InvoiceShapExplainer,
    get_model_feature_names,
    unwrap_pipeline,
)
from app.risk_cashflow import ensure_is_paid, score_invoices


def extract_ohe_categories(preprocessor) -> dict[str, list]:
    """Inspect a fitted ColumnTransformer to read exact OneHotEncoder categories per column."""
    cat_map = {}
    if preprocessor is None or not hasattr(preprocessor, "transformers_"):
        return cat_map

    for _, trans, cols in preprocessor.transformers_:
        if trans in ("drop", "passthrough"):
            continue
        ohe = None
        if hasattr(trans, "categories_"):
            ohe = trans
        elif hasattr(trans, "named_steps"):
            for step in trans.named_steps.values():
                if hasattr(step, "categories_"):
                    ohe = step
                    break
        if ohe is not None and isinstance(cols, (list, tuple, np.ndarray)):
            for col, cats in zip(cols, ohe.categories_):
                cat_map[str(col)] = list(cats)
    return cat_map


def map_dataset_to_model_features(df: pd.DataFrame, clf_model, reg_model) -> pd.DataFrame:
    """Align cleaned_invoices_sample.csv columns to the exact features expected by Week 4/5 models."""
    data = ensure_is_paid(df)
    clf_pre, _ = unwrap_pipeline(clf_model)
    reg_pre, _ = unwrap_pipeline(reg_model) if reg_model is not None else (None, None)

    ohe_cats = {}
    ohe_cats.update(extract_ohe_categories(reg_pre))
    ohe_cats.update(extract_ohe_categories(clf_pre))
    print("Detected OneHotEncoder categories:", {k: v[:6] for k, v in ohe_cats.items()})

    # 1. invoice_amount
    if "invoice_amount" not in data.columns:
        data["invoice_amount"] = data["total_amount"].astype(float)

    # 2. payment_terms (adapt automatically to either numeric days or string like 'Net 30')
    if "payment_terms" not in data.columns:
        inv_dt = pd.to_datetime(data["invoice_date"], errors="coerce")
        due_dt = pd.to_datetime(data["due_date"], errors="coerce")
        term_days = (due_dt - inv_dt).dt.days.fillna(30).clip(lower=0).astype(int)

        if "payment_terms" in ohe_cats and len(ohe_cats["payment_terms"]) > 0:
            cats = ohe_cats["payment_terms"]
            if all(isinstance(c, str) for c in cats):
                def _match_term(d):
                    for c in cats:
                        if str(d) in c:
                            return c
                    return cats[0]
                data["payment_terms"] = term_days.map(_match_term)
            else:
                data["payment_terms"] = term_days
        else:
            data["payment_terms"] = term_days

    # 3. customer_segment (map invoice size tiers to the exact categories learned by the model)
    if "customer_segment" not in data.columns:
        seg_cats = ohe_cats.get("customer_segment", ["SMB", "Mid-Market", "Enterprise"])
        if len(seg_cats) == 1:
            data["customer_segment"] = seg_cats[0]
        else:
            # Assign segments deterministically from total invoice amount quantiles
            ranks = data["invoice_amount"].rank(method="first")
            data["customer_segment"] = pd.qcut(
                ranks, q=len(seg_cats), labels=list(seg_cats)
            ).astype(str)

    # 4. country
    if "country" not in data.columns:
        if "customer_country" in data.columns:
            data["country"] = data["customer_country"].astype(str)
        else:
            data["country"] = "USA"

    # Ensure invoice_id and invoice_number are strings
    data["invoice_id"] = data["invoice_id"].astype(str)
    if "invoice_number" not in data.columns:
        data["invoice_number"] = data["invoice_id"]
    data["invoice_number"] = data["invoice_number"].astype(str)
    data["customer_id"] = data["customer_id"].astype(str)
    return data


def main():
    clf_path = ROOT / "models" / "late_payment_model_pipeline.joblib"
    reg_path = ROOT / "models" / "delay_prediction_pipeline.joblib"

    if not clf_path.exists():
        raise FileNotFoundError(f"Missing Week 4 model: {clf_path}")

    print("Loading saved Week 4 & Week 5 models...")
    clf_model = safe_load_joblib(clf_path)
    reg_model = safe_load_joblib(reg_path) if reg_path.exists() else None

    clf_features = get_model_feature_names(clf_model)
    reg_features = get_model_feature_names(reg_model) if reg_model is not None else []
    print("CLF features:", clf_features)
    print("REG features:", reg_features)

    # Find source data (prefers test.parquet if present, else cleaned_invoices_sample.csv)
    data_candidates = [
        ROOT / "data" / "test.parquet",
        ROOT / "data" / "cleaned_invoices_sample.csv",
        ROOT / "cleaned_invoices_sample.csv",
    ]
    src = next((p for p in data_candidates if p.exists()), None)
    if src is None:
        raise FileNotFoundError("Place test.parquet or cleaned_invoices_sample.csv in data/ or project root.")

    print(f"Loading dataset: {src}")
    df = pd.read_parquet(src) if src.suffix == ".parquet" else pd.read_csv(src)
    if len(df) > 10000:
        df = df.head(10000).copy()

    df = map_dataset_to_model_features(df, clf_model, reg_model)

    # Score with Week 4 late-payment classifier
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df["late_prob"] = clf_model.predict_proba(df[clf_features])[:, 1].round(4)

    # Score with Week 5 delay regressor
    if reg_model is not None and set(reg_features).issubset(df.columns):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw_delay = reg_model.predict(df[reg_features])
        df["expected_delay"] = np.clip(raw_delay, 0, 60).round(2)
    else:
        df["expected_delay"] = np.round(df["late_prob"] * 25.0, 2)

    due_dt = pd.to_datetime(df["due_date"], errors="coerce")
    df["expected_payment_date"] = (
        due_dt + pd.to_timedelta(df["expected_delay"].round().astype(int), unit="D")
    ).dt.strftime("%Y-%m-%d")

    df = score_invoices(df)

    # Save scored dataset for FastAPI
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    out_csv = data_dir / "predictions_dataset.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved scored predictions dataset: {out_csv} ({len(df):,} rows)")
    print("Risk tier breakdown:", df["risk_category"].value_counts().to_dict())
    print(
        f"Late probability range: min={df['late_prob'].min():.4f}, "
        f"median={df['late_prob'].median():.4f}, max={df['late_prob'].max():.4f}"
    )

    # Generate all 4 SHAP plots in docs/
    import shap
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)

    sample_df = df.head(400).copy()
    inv_exp = InvoiceShapExplainer(clf_model, sample_df, clf_features)
    shap_vals, X_trans, feature_names = inv_exp.compute_shap_matrix(sample_df)

    shap_exp = shap.Explanation(
        values=shap_vals,
        base_values=np.repeat(inv_exp.base_value, len(shap_vals)),
        data=X_trans,
        feature_names=feature_names,
    )

    # 1. Global Feature Importance Plot (Bar)
    plt.figure(figsize=(9, 5))
    shap.plots.bar(shap_exp, max_display=10, show=False)
    plt.title("Global Feature Importance (SHAP) — InvoiceIQ Late-Payment Model")
    plt.tight_layout()
    plt.savefig(docs_dir / "shap_global_importance.png", dpi=150)
    plt.close()

    # 2. Global Summary Plot (Beeswarm)
    plt.figure(figsize=(9, 5))
    shap.plots.beeswarm(shap_exp, max_display=10, show=False)
    plt.title("SHAP Summary Plot — Late-Payment Risk Drivers")
    plt.tight_layout()
    plt.savefig(docs_dir / "shap_summary_plot.png", dpi=150)
    plt.close()

    # Pick highest-risk invoice in sample for per-invoice plots
    idx = int(np.argmax(sample_df["late_prob"].to_numpy()))

    # 3. Per-Invoice Waterfall Plot
    plt.figure(figsize=(9, 5))
    shap.plots.waterfall(shap_exp[idx], max_display=10, show=False)
    plt.tight_layout()
    plt.savefig(docs_dir / "shap_waterfall_invoice.png", dpi=150)
    plt.close()

    # 4. Per-Invoice Force Plot
    shap.plots.force(
        inv_exp.base_value,
        shap_vals[idx],
        np.round(X_trans[idx], 3),
        feature_names=feature_names,
        matplotlib=True,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(docs_dir / "shap_force_invoice.png", dpi=150)
    plt.close()

    top_row = sample_df.iloc[[idx]]
    reasons = inv_exp.explain_row(top_row, top_n=4)
    print(
        f"\nSample High-Risk Invoice: {top_row.iloc[0]['invoice_number']} "
        f"(ID: {top_row.iloc[0]['invoice_id']}) | Prob: {top_row.iloc[0]['late_prob']:.4f} | "
        f"Risk: {top_row.iloc[0]['risk_category']}"
    )
    for r in reasons:
        print(f"  - {r['reason']} (SHAP: {r['shap_impact']:+.4f})")

    print("\nSaved all 4 SHAP plots into docs/!")
    print("Next commands:  pytest -v   and   uvicorn app.main:app --reload")


if __name__ == "__main__":
    main()
