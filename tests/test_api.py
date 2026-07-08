from fastapi.testclient import TestClient
import pytest
from api.main import app
import api.main as main_module

client = TestClient(app)

def test_health_endpoint():
    # Check that health endpoint always returns status and load flags
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data
    assert "scaler_loaded" in data
    assert "best_model_name" in data

def test_predict_endpoint_with_mocks():
    # Setup mocks on api.main module level to decouple tests from model files
    class MockModel:
        def predict_proba(self, X):
            import numpy as np
            # Return 85% probability for the positive class (Class 1)
            return np.array([[0.15, 0.85]])

    class MockScaler:
        def transform(self, df):
            return df.values

    main_module.model = MockModel()
    main_module.scaler = MockScaler()
    main_module.metadata = {
        "amount_mean": 100.0,
        "amount_std": 50.0,
        "feature_cols": ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)] + ["TransactionHour", "LogAmount", "AmountZScore"]
    }
    main_module.config = {
        "thresholds": {
            "decline": 0.70,
            "manual_review": 0.20
        }
    }
    main_module.shap_background = None

    payload = {
        "Time": 250.0,
        "Amount": 150.0,
        **{f"V{i}": 0.0 for i in range(1, 29)}
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    # 0.85 should trigger "DECLINE"
    assert data["risk_score"] == pytest.approx(0.85)
    assert data["decision"] == "DECLINE"
    assert "latency_ms" in data
    assert "explanations" in data

def test_predict_endpoint_missing_parameters():
    # The Pydantic model requires Time and Amount. Check if omitting them returns 422 validation error.
    payload = {
        **{f"V{i}": 0.0 for i in range(1, 29)}
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
