from fastapi.testclient import TestClient
from app.main import DATA, app

client = TestClient(app)
SAMPLE_ROW = DATA.iloc[0]
VALID_ID = str(SAMPLE_ROW["invoice_id"])
VALID_NUMBER = str(SAMPLE_ROW["invoice_number"])


def test_health_check():
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["records_loaded"] > 0


def test_invoice_prediction_by_id():
    res = client.get(f"/invoice/{VALID_ID}")
    assert res.status_code == 200
    body = res.json()
    assert body["invoice_id"] == VALID_ID
    assert 0.0 <= body["prediction_probability"] <= 1.0
    assert body["delay_risk"] in {"LOW", "MEDIUM", "HIGH"}
    assert len(body["top_reasons"]) >= 3


def test_invoice_prediction_by_invoice_number():
    res = client.get(f"/invoice/{VALID_NUMBER}")
    assert res.status_code == 200
    body = res.json()
    assert body["invoice_number"] == VALID_NUMBER
    assert body["expected_payment_date"]


def test_invoice_unknown_id_returns_404():
    res = client.get("/invoice/INV-DOES-NOT-EXIST-999")
    assert res.status_code == 404
    assert "not found" in res.json()["detail"].lower()


def test_customers_risk_success():
    res = client.get("/customers/risk?limit=5")
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == len(body["customers"])
    assert body["count"] <= 5


def test_customers_risk_invalid_category_returns_422():
    res = client.get("/customers/risk?risk_category=CRITICAL")
    assert res.status_code == 422


def test_cashflow_valid_and_invalid_inputs():
    ok = client.get("/cashflow?horizon_days=60")
    assert ok.status_code == 200
    body = ok.json()
    assert body["selected_horizon_days"] == 60
    assert body["forecast"]["best_case"] >= body["forecast"]["worst_case"]

    bad_horizon = client.get("/cashflow?horizon_days=45")
    assert bad_horizon.status_code == 422

    bad_date = client.get("/cashflow?horizon_days=30&as_of_date=not-a-date")
    assert bad_date.status_code == 422


def test_explain_invoice_success_and_404():
    ok = client.get(f"/explain/{VALID_NUMBER}")
    assert ok.status_code == 200
    body = ok.json()
    assert body["invoice_number"] == VALID_NUMBER
    assert len(body["top_reasons"]) >= 3
    assert len(body["feature_contributions"]) >= 3

    missing = client.get("/explain/UNKNOWN-999")
    assert missing.status_code == 404
