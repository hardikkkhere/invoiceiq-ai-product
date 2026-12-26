from typing import List, Literal, Union
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "InvoiceIQ Explainable AI API"
    records_loaded: int
    shap_model_loaded: bool


class FeatureContribution(BaseModel):
    feature: str
    value: Union[float, str]
    shap_impact: float
    reason: str


class InvoicePredictionResponse(BaseModel):
    invoice_id: str
    invoice_number: str
    customer_id: str
    customer_name: str
    customer_segment: str
    country: str
    currency: str
    invoice_amount: float
    payment_terms: Union[int, str]
    due_date: str
    prediction_probability: float = Field(..., ge=0.0, le=1.0)
    expected_delay_days: float
    invoice_risk_score: float = Field(..., ge=0.0, le=100.0)
    delay_risk: Literal["LOW", "MEDIUM", "HIGH"]
    expected_payment_date: str
    top_reasons: List[str]


class CustomerRiskItem(BaseModel):
    customer_id: str
    customer_name: str
    total_invoices: int
    risk_score: float = Field(..., ge=0.0, le=100.0)
    risk_category: Literal["LOW", "MEDIUM", "HIGH"]
    outstanding_amount: float
    average_delay_days: float
    late_payment_pct: float


class CustomerRiskResponse(BaseModel):
    count: int
    customers: List[CustomerRiskItem]


class CashflowScenario(BaseModel):
    horizon_days: int
    as_of_date: str
    invoice_count: int
    best_case: float
    expected_collection: float
    worst_case: float


class CashflowResponse(BaseModel):
    selected_horizon_days: int
    forecast: CashflowScenario


class ExplainResponse(BaseModel):
    invoice_id: str
    invoice_number: str
    prediction_probability: float = Field(..., ge=0.0, le=1.0)
    delay_risk: Literal["LOW", "MEDIUM", "HIGH"]
    expected_payment_date: str
    top_reasons: List[str]
    feature_contributions: List[FeatureContribution]
