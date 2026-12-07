from pathlib import Path
from fastapi.testclient import TestClient
import pandas as pd
import pytest

from src.app import app
from src.train import evaluate_promotion_gate, generate_churn_data


client = TestClient(app)


def test_generate_churn_data_shape_and_columns():
    df = generate_churn_data(n_samples=100, random_state=42)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 100
    expected_cols = {
        "tenure",
        "monthly_charges",
        "total_charges",
        "contract_type",
        "tech_support",
        "churn",
    }
    assert set(df.columns) == expected_cols


def test_generate_churn_data_target_values():
    df = generate_churn_data(n_samples=200, random_state=42)
    assert set(df["churn"].unique()).issubset({0, 1})
    assert df["churn"].nunique() == 2


def test_promotion_gate_passes_at_threshold():
    assert evaluate_promotion_gate(0.70, threshold=0.70) is True


def test_promotion_gate_passes_above_threshold():
    assert evaluate_promotion_gate(0.82, threshold=0.70) is True


def test_promotion_gate_blocks_below_threshold():
    assert evaluate_promotion_gate(0.69, threshold=0.70) is False


def test_health_endpoint_ok():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data


def test_predict_high_churn_risk_customer():
    payload = {
        "tenure": 2,
        "monthly_charges": 105.0,
        "total_charges": 210.0,
        "contract_type": "Month-to-month",
        "tech_support": "No",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["churn_prediction"] in (0, 1)
    assert data["churn_label"] in ("Churn", "Stay")
    assert 0.0 <= data["churn_probability"] <= 1.0


def test_predict_low_churn_risk_customer():
    payload = {
        "tenure": 60,
        "monthly_charges": 35.0,
        "total_charges": 2100.0,
        "contract_type": "Two year",
        "tech_support": "Yes",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["churn_prediction"] in (0, 1)
    assert 0.0 <= data["churn_probability"] <= 1.0


def test_predict_invalid_contract_type_returns_422():
    payload = {
        "tenure": 12,
        "monthly_charges": 70.0,
        "total_charges": 840.0,
        "contract_type": "InvalidContract",
        "tech_support": "Yes",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_negative_monthly_charges_returns_422():
    payload = {
        "tenure": 12,
        "monthly_charges": -15.0,
        "total_charges": 840.0,
        "contract_type": "One year",
        "tech_support": "Yes",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_missing_model_returns_503(monkeypatch, tmp_path: Path):
    missing_path = tmp_path / "missing_model.joblib"
    monkeypatch.setattr("src.app.model", None)
    monkeypatch.setattr("src.app.MODEL_PATH", missing_path)
    response = client.post(
        "/predict",
        json={
            "tenure": 10,
            "monthly_charges": 60.0,
            "total_charges": 600.0,
            "contract_type": "Month-to-month",
            "tech_support": "No",
        },
    )
    assert response.status_code == 503