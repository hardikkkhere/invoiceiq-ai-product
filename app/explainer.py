from typing import Any
import numpy as np
import pandas as pd

try:
    import shap
except ImportError:
    shap = None


def unwrap_pipeline(model_obj: Any):
    """Extract (preprocessor, estimator) from a Pipeline or CalibratedClassifierCV."""
    if hasattr(model_obj, "calibrated_classifiers_"):
        base_pipe = model_obj.calibrated_classifiers_[0].estimator
    else:
        base_pipe = model_obj

    if hasattr(base_pipe, "named_steps"):
        steps = list(base_pipe.named_steps.values())
        if len(steps) >= 2:
            return steps[0], steps[-1]
        return None, steps[0]
    return None, base_pipe


def get_model_feature_names(model_obj: Any) -> list[str]:
    """Return input feature names expected by a Pipeline or CalibratedClassifierCV."""
    if hasattr(model_obj, "feature_names_in_"):
        return list(model_obj.feature_names_in_)
    if hasattr(model_obj, "calibrated_classifiers_"):
        est = model_obj.calibrated_classifiers_[0].estimator
        if hasattr(est, "feature_names_in_"):
            return list(est.feature_names_in_)
    return []


def format_reason(feature: str, value: Any, shap_val: float) -> str:
    """Convert a SHAP feature contribution into a clear plain-language reason."""
    direction = "increases" if shap_val > 0 else "reduces"

    if feature in {"customer_late_rate", "cust_late_rate", "hist_late_rate"}:
        pct = float(value) * 100.0 if float(value) <= 1.0 else float(value)
        return f"Customer paid late on {pct:.0f}% of earlier invoices."

    if feature in {"invoice_amount", "total_amount", "amount"}:
        return f"Invoice amount of {float(value):,.2f} {direction} late-payment risk."

    if feature in {"payment_terms", "payment_term_days", "payment_terms_days"}:
        if isinstance(value, (int, float, np.number)):
            return f"Payment terms of {int(float(value))} days {direction} delay likelihood."
        return f"Payment terms ({value}) {direction} delay likelihood."

    if feature == "customer_segment":
        if shap_val > 0:
            return f"Customer segment ({value}) is associated with higher late-payment risk."
        return f"Customer segment ({value}) is associated with lower late-payment risk."

    if feature in {"country", "customer_country"}:
        return f"Customer region ({value}) {direction} late-payment likelihood."

    if feature == "customer_id":
        return f"Historical account profile ({value}) {direction} late-payment risk."

    if feature in {"customer_avg_delay", "cust_avg_delay", "expected_delay"}:
        return f"Expected/historical delay of {float(value):.1f} days {direction} risk."

    label = feature.replace("_", " ").capitalize()
    if isinstance(value, (int, float, np.number)):
        return f"{label} ({float(value):.2f}) {direction} late-payment risk."
    return f"{label} ({value}) {direction} late-payment risk."


class InvoiceShapExplainer:
    def __init__(self, pipeline: Any, background_df: pd.DataFrame, feature_cols: list[str]):
        if shap is None:
            raise RuntimeError("The 'shap' library is not installed.")
        self.pipeline = pipeline
        self.feature_cols = [c for c in feature_cols if c in background_df.columns]
        self.preprocessor, self.estimator = unwrap_pipeline(pipeline)

        bg = background_df[self.feature_cols].sample(
            min(300, len(background_df)), random_state=42
        )
        X_bg = self._transform(bg)
        self.transformed_names = self._get_feature_names()
        self.explainer = shap.LinearExplainer(self.estimator, X_bg)
        self.base_value = float(np.ravel(self.explainer.expected_value)[-1])

    def _transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.preprocessor is not None:
            X = self.preprocessor.transform(df[self.feature_cols])
        else:
            X = df[self.feature_cols].to_numpy()
        return X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)

    def _get_feature_names(self) -> list[str]:
        if self.preprocessor is not None and hasattr(self.preprocessor, "get_feature_names_out"):
            return list(self.preprocessor.get_feature_names_out())
        return list(self.feature_cols)

    def _map_to_raw_feature(self, transformed_name: str) -> str:
        clean = transformed_name.split("__", 1)[-1]
        for raw in sorted(self.feature_cols, key=len, reverse=True):
            if clean == raw or clean.startswith(f"{raw}_"):
                return raw
        return clean

    def compute_shap_matrix(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
        X_trans = self._transform(df)
        raw_shap = self.explainer.shap_values(X_trans)
        if isinstance(raw_shap, list):
            raw_shap = raw_shap[-1]
        shap_arr = np.asarray(raw_shap, dtype=float)
        if shap_arr.ndim == 3:
            shap_arr = shap_arr[:, :, -1]
        clean_names = [n.split("__", 1)[-1] for n in self.transformed_names]
        return shap_arr, X_trans, clean_names

    def explain_row(self, row_df: pd.DataFrame, top_n: int = 4) -> list[dict]:
        shap_arr, _, _ = self.compute_shap_matrix(row_df)
        shap_vec = shap_arr[0] if shap_arr.ndim == 2 else shap_arr

        grouped_impacts: dict[str, float] = {f: 0.0 for f in self.feature_cols}
        for t_name, sv in zip(self.transformed_names, shap_vec):
            raw_feat = self._map_to_raw_feature(t_name)
            grouped_impacts[raw_feat] = grouped_impacts.get(raw_feat, 0.0) + float(sv)

        ranked = sorted(
            grouped_impacts.items(), key=lambda item: abs(item[1]), reverse=True
        )[:top_n]

        results = []
        for feat, impact in ranked:
            val = row_df.iloc[0][feat] if feat in row_df.columns else 0.0
            clean_val = (
                round(float(val), 4)
                if isinstance(val, (int, float, np.number))
                else str(val)
            )
            results.append(
                {
                    "feature": feat,
                    "value": clean_val,
                    "shap_impact": round(impact, 4),
                    "reason": format_reason(feat, val, impact),
                }
            )
        return results


def fallback_reasons(row: pd.Series, top_n: int = 4) -> list[dict]:
    """Used only if no SHAP explainer could be initialized."""
    amount = float(row.get("invoice_amount", row.get("total_amount", 0.0)))
    terms = row.get("payment_terms", 30)
    segment = str(row.get("customer_segment", "SMB"))
    prob = float(row.get("late_prob", 0.35))

    candidates = [
        ("invoice_amount", amount, (amount / 50000.0) - 0.3),
        ("payment_terms", terms, 0.18 if str(terms) in {"45", "60", "Net 45", "Net 60"} else -0.12),
        ("customer_segment", segment, (prob - 0.35) * 1.1),
    ]
    ranked = sorted(candidates, key=lambda x: abs(x[2]), reverse=True)[:top_n]
    return [
        {
            "feature": f,
            "value": round(float(v), 4) if isinstance(v, (int, float, np.number)) else str(v),
            "shap_impact": round(float(s), 4),
            "reason": format_reason(f, v, float(s)),
        }
        for f, v, s in ranked
    ]
