"""
Build the InvoiceIQ Week 7 models, scored API dataset, and all 4 SHAP plots
directly from your full cleaned_invoices.csv file.

Usage:
    python scripts/train_and_prepare.py
    python scripts/train_and_prepare.py --csv "C:\path\to\cleaned_invoices.csv"
"""

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import classification_report, roc_auc_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.explainer import InvoiceShapExplainer, unwrap_pipeline
from app.risk_cashflow import ensure_is_paid, score_invoices

NUM_FEATURES = [
    "payment_term_days",
    "total_amount",
    "quantity",
    "unit_price",
    "discount_percent",
    "tax_percent",
    "shipping_cost",
    "invoice_month",
    "invoice_dayofweek",
    "customer_late_rate",
    "customer_avg_delay",
    "customer_invoice_count",
]

CAT_FEATURES = [
    "customer_country",
    "currency",
    "payment_method",
    "order_channel",
    "product_category",
]

ALL_FEATURES = NUM_FEATURES + CAT_FEATURES


def find_cleaned_csv(explicit_path: str | None) -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"Specified CSV not found: {p}")

    local_candidates = [
        ROOT / "data" / "cleaned_invoices.csv",
        ROOT / "cleaned_invoices.csv",
    ]
    for p in local_candidates:
        if p.exists():
            return p

    print("Searching your user folder for cleaned_invoices.csv ...")
    for found in Path.home().rglob("cleaned_invoices.csv"):
        if ".venv" not in found.parts:
            return found

    raise FileNotFoundError(
        "Could not find cleaned_invoices.csv. Pass its path via --csv <path>."
    )


def sample_across_full_csv(csv_path: Path, target_rows: int = 20000) -> pd.DataFrame:
    """Stream cleaned_invoices.csv in chunks so we capture on-time, late, and unpaid rows."""
    print(f"Scanning full dataset in chunks: {csv_path}")
    chunks_sampled = []
    status_counts = {}
    late_counts = {}
    total_seen = 0

    for i, chunk in enumerate(pd.read_csv(csv_path, chunksize=100_000, low_memory=False)):
        total_seen += len(chunk)
        if "payment_status" in chunk.columns:
            for k, v in chunk["payment_status"].value_counts(dropna=False).items():
                status_counts[str(k)] = status_counts.get(str(k), 0) + int(v)
        if "is_paid_late" in chunk.columns:
            for k, v in chunk["is_paid_late"].value_counts(dropna=False).items():
                late_counts[int(k)] = late_counts.get(int(k), 0) + int(v)

        # Sample up to 1,200 rows per 100k chunk, prioritizing stratified balance of late & unpaid rows
        if "is_paid_late" in chunk.columns and chunk["is_paid_late"].nunique() > 1:
            part = chunk.groupby("is_paid_late", group_keys=False).apply(
                lambda g: g.sample(min(len(g), 600), random_state=42 + i)
            )
        else:
            part = chunk.sample(min(len(chunk), 1000), random_state=42 + i)
        chunks_sampled.append(part)

    print(f"Total rows scanned: {total_seen:,}")
    print("payment_status distribution (full file):", status_counts)
    print("is_paid_late distribution (full file):  ", late_counts)

    df = pd.concat(chunks_sampled, ignore_index=True)
    if len(df) > target_rows:
        if "is_paid_late" in df.columns and df["is_paid_late"].nunique() > 1:
            per_cls = target_rows // 2
            df = (
                df.groupby("is_paid_late", group_keys=False)
                .apply(lambda g: g.sample(min(len(g), per_cls), random_state=42))
                .reset_index(drop=True)
            )
        else:
            df = df.sample(target_rows, random_state=42).reset_index(drop=True)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = ensure_is_paid(df)
    inv_dt = pd.to_datetime(data["invoice_date"], errors="coerce")
    due_dt = pd.to_datetime(data["due_date"], errors="coerce")

    data["payment_term_days"] = (due_dt - inv_dt).dt.days.fillna(30).clip(lower=0)
    data["invoice_month"] = inv_dt.dt.month.fillna(1).astype(int)
    data["invoice_dayofweek"] = inv_dt.dt.dayofweek.fillna(0).astype(int)

    # Sort chronologically to compute leak-free prior customer history
    data = data.sort_values(["customer_id", "invoice_date", "invoice_id"]).reset_index(drop=True)
    pos_delay = data["payment_delay_days"].clip(lower=0) if "payment_delay_days" in data.columns else pd.Series(0.0, index=data.index)
    data["_pos_delay"] = pos_delay

    grp = data.groupby("customer_id", sort=False)
    prior_count = grp.cumcount()
    prior_late_sum = grp["is_paid_late"].cumsum() - data["is_paid_late"]
    prior_delay_sum = grp["_pos_delay"].cumsum() - data["_pos_delay"]

    global_late_rate = float(data["is_paid_late"].mean())
    global_avg_delay = float(data["_pos_delay"].mean())

    data["customer_invoice_count"] = prior_count.astype(float)
    data["customer_late_rate"] = np.where(
        prior_count > 0, prior_late_sum / prior_count, global_late_rate
    )
    data["customer_avg_delay"] = np.where(
        prior_count > 0, prior_delay_sum / prior_count, global_avg_delay
    )
    data.drop(columns=["_pos_delay"], inplace=True)
    return data


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ]
    )


def generate_shap_plots(clf_pipeline: Pipeline, df: pd.DataFrame, docs_dir: Path):
    import shap
    docs_dir.mkdir(parents=True, exist_ok=True)
    preprocessor, estimator = unwrap_pipeline(clf_pipeline)
    sample_df = df.head(400).copy()
    X_trans = preprocessor.transform(sample_df[ALL_FEATURES])
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    feature_names = [n.split("__", 1)[-1] for n in preprocessor.get_feature_names_out()]
    explainer = shap.LinearExplainer(estimator, X_trans)
    shap_vals = explainer.shap_values(X_trans)

    shap_exp = shap.Explanation(
        values=shap_vals,
        base_values=np.repeat(explainer.expected_value, len(shap_vals)),
        data=X_trans,
        feature_names=feature_names,
    )

    # 1. Global Importance Plot
    plt.figure(figsize=(9, 6))
    shap.plots.bar(shap_exp, max_display=12, show=False)
    plt.title("Global Feature Importance (SHAP) — InvoiceIQ Late-Payment Model")
    plt.tight_layout()
    plt.savefig(docs_dir / "shap_global_importance.png", dpi=150)
    plt.close()

    # 2. Global Summary Plot
    plt.figure(figsize=(9, 6))
    shap.plots.beeswarm(shap_exp, max_display=12, show=False)
    plt.title("SHAP Summary Plot — Late-Payment Risk Drivers")
    plt.tight_layout()
    plt.savefig(docs_dir / "shap_summary_plot.png", dpi=150)
    plt.close()

    # Pick highest-risk invoice in sample for per-invoice plots
    idx = int(np.argmax(sample_df["late_prob"].to_numpy()))

    # 3. Per-Invoice Waterfall Plot
    plt.figure(figsize=(9, 6))
    shap.plots.waterfall(shap_exp[idx], max_display=10, show=False)
    plt.tight_layout()
    plt.savefig(docs_dir / "shap_waterfall_invoice.png", dpi=150)
    plt.close()

    # 4. Per-Invoice Force Plot
    shap.plots.force(
        explainer.expected_value,
        shap_vals[idx],
        np.round(X_trans[idx], 3),
        feature_names=feature_names,
        matplotlib=True,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(docs_dir / "shap_force_invoice.png", dpi=150)
    plt.close()

    # Plain-language reasons preview
    inv_exp = InvoiceShapExplainer(clf_pipeline, sample_df, ALL_FEATURES)
    top_row = sample_df.iloc[[idx]]
    reasons = inv_exp.explain_row(top_row, top_n=4)
    print(
        f"\nTop High-Risk Invoice: {top_row.iloc[0]['invoice_number']} "
        f"(ID: {top_row.iloc[0]['invoice_id']}) | Prob: {top_row.iloc[0]['late_prob']:.4f}"
    )
    for r in reasons:
        print(f"  - {r['reason']} (SHAP: {r['shap_impact']:+.4f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=None, help="Path to cleaned_invoices.csv")
    args = parser.parse_args()

    csv_path = find_cleaned_csv(args.csv)
    df = sample_across_full_csv(csv_path, target_rows=20000)

    # Ensure we have a target label with 2 classes
    if "is_paid_late" not in df.columns:
        df["is_paid_late"] = (df.get("payment_delay_days", 0) > 0).astype(int)

    if df["is_paid_late"].nunique() < 2:
        raise ValueError(
            "Your cleaned_invoices.csv only has 1 class in is_paid_late across the entire file! "
            "Check your cleaning script or download test.parquet / train.parquet from Google Drive."
        )

    df = engineer_features(df)

    X = df[ALL_FEATURES]
    y_cls = df["is_paid_late"].astype(int)
    y_reg = df["payment_delay_days"].clip(lower=0, upper=60).astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cls, test_size=0.2, random_state=42, stratify=y_cls
    )

    clf_pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)),
        ]
    )
    clf_pipeline.fit(X_train, y_train)
    test_probs = clf_pipeline.predict_proba(X_test)[:, 1]
    print(f"\nClassifier ROC-AUC: {roc_auc_score(y_test, test_probs):.4f}")
    print(classification_report(y_test, (test_probs >= 0.35).astype(int)))

    # Train Week 5 Ridge regression model for expected_delay (days)
    reg_pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("reg", Ridge(alpha=1.0)),
        ]
    )
    late_mask = y_cls == 1
    if late_mask.sum() >= 50:
        reg_pipeline.fit(X[late_mask], y_reg[late_mask])
        preds_reg = np.clip(reg_pipeline.predict(X[late_mask]), 0, 60)
        print(f"Delay Regressor MAE (on late invoices): {mean_absolute_error(y_reg[late_mask], preds_reg):.2f} days")
    else:
        reg_pipeline.fit(X, y_reg)

    # Save models
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump(clf_pipeline, models_dir / "late_payment_model_pipeline.joblib")
    joblib.dump(reg_pipeline, models_dir / "delay_prediction_pipeline.joblib")
    print("Saved models into models/")

    # Score sampled dataset for FastAPI
    df["late_prob"] = clf_pipeline.predict_proba(X)[:, 1].round(4)
    df["expected_delay"] = np.where(
        df["late_prob"] >= 0.35,
        np.clip(reg_pipeline.predict(X), 0, 60).round(2),
        0.0,
    )
    due_dt = pd.to_datetime(df["due_date"], errors="coerce")
    df["expected_payment_date"] = (
        due_dt + pd.to_timedelta(df["expected_delay"].round().astype(int), unit="D")
    ).dt.strftime("%Y-%m-%d")
    df = score_invoices(df)

    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    out_csv = data_dir / "predictions_dataset.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved scored API dataset: {out_csv} ({len(df):,} rows)")

    # Generate all 4 SHAP plots
    generate_shap_plots(clf_pipeline, df, ROOT / "docs")
    print("\nAll 4 SHAP plots saved into docs/. You can now run 'pytest -v' and 'uvicorn app.main:app --reload'!")


if __name__ == "__main__":
    main()
