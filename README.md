# InvoiceIQ — Explainable AI Accounts Receivable & Cashflow Platform

InvoiceIQ is an end-to-end AI product built during the Orvians Technologies AI/ML Internship. It predicts late invoice payments, estimates payment delays, scores customer credit risk (0–100), forecasts 30/60/90-day cashflow scenarios, and explains every prediction using SHAP feature attributions.

## System Architecture

```mermaid
flowchart LR
    A[Cleaned Invoice Dataset] --> B[ML Pipelines\nClassifier + Delay Regressor]
    B --> C[SHAP Explainability &\nRisk / Cashflow Engine]
    C --> D[FastAPI Backend\n5 Live Endpoints]
    D <--> E[5-Page Streamlit Dashboard\nLive Interactive UI]
    E --> F[Finance & Collections Team]
