import pytest
import numpy as np
import pandas as pd
from api.utils import preprocess_transaction, get_risk_decision

def test_feature_engineering_math():
    # Mock scaler metadata
    metadata = {
        "amount_mean": 100.0,
        "amount_std": 50.0,
        "feature_cols": ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)] + ["TransactionHour", "LogAmount", "AmountZScore"]
    }
    
    # Mock transaction
    # Time: 3600 seconds = 1 hour
    # Amount: 200.0
    tx = {
        "Time": 3600.0,
        "Amount": 200.0,
        **{f"V{i}": 0.0 for i in range(1, 29)}
    }
    
    # We create a dummy scaler that just returns the original array (does not modify it)
    class MockScaler:
        def transform(self, df):
            return df.values

    scaler = MockScaler()
    scaled_tx, df_tx = preprocess_transaction(tx, metadata, scaler)
    
    # Verify calculated values
    assert df_tx.loc[0, "TransactionHour"] == 1.0  # (3600 // 3600) % 24
    assert df_tx.loc[0, "LogAmount"] == pytest.approx(np.log1p(200.0))
    assert df_tx.loc[0, "AmountZScore"] == pytest.approx((200.0 - 100.0) / 50.0)

def test_missing_fields_handling():
    metadata = {
        "amount_mean": 100.0,
        "amount_std": 50.0,
        "feature_cols": ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)] + ["TransactionHour", "LogAmount", "AmountZScore"]
    }
    
    # Empty transaction dict
    tx = {f"V{i}": 0.0 for i in range(1, 29)}
    
    class MockScaler:
        def transform(self, df):
            return df.values

    # Preprocessing should set defaults and work without throwing key error
    scaled_tx, df_tx = preprocess_transaction(tx, metadata, MockScaler())
    
    assert df_tx.loc[0, "Time"] == 0.0
    assert df_tx.loc[0, "Amount"] == 0.0

def test_risk_decision_thresholds():
    config = {
        "thresholds": {
            "decline": 0.70,
            "manual_review": 0.20
        }
    }
    
    assert get_risk_decision(0.85, config) == "DECLINE"
    assert get_risk_decision(0.70, config) == "DECLINE"
    assert get_risk_decision(0.50, config) == "MANUAL_REVIEW"
    assert get_risk_decision(0.20, config) == "MANUAL_REVIEW"
    assert get_risk_decision(0.19, config) == "APPROVE"
    assert get_risk_decision(0.00, config) == "APPROVE"
