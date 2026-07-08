from pydantic import BaseModel, Field
from typing import List, Dict, Any

class TransactionInput(BaseModel):
    Time: float = Field(..., description="Seconds elapsed since the first transaction", example=100.0)
    Amount: float = Field(..., description="Transaction amount", example=120.50)
    V1: float = Field(0.0, description="PCA component V1")
    V2: float = Field(0.0, description="PCA component V2")
    V3: float = Field(0.0, description="PCA component V3")
    V4: float = Field(0.0, description="PCA component V4")
    V5: float = Field(0.0, description="PCA component V5")
    V6: float = Field(0.0, description="PCA component V6")
    V7: float = Field(0.0, description="PCA component V7")
    V8: float = Field(0.0, description="PCA component V8")
    V9: float = Field(0.0, description="PCA component V9")
    V10: float = Field(0.0, description="PCA component V10")
    V11: float = Field(0.0, description="PCA component V11")
    V12: float = Field(0.0, description="PCA component V12")
    V13: float = Field(0.0, description="PCA component V13")
    V14: float = Field(0.0, description="PCA component V14")
    V15: float = Field(0.0, description="PCA component V15")
    V16: float = Field(0.0, description="PCA component V16")
    V17: float = Field(0.0, description="PCA component V17")
    V18: float = Field(0.0, description="PCA component V18")
    V19: float = Field(0.0, description="PCA component V19")
    V20: float = Field(0.0, description="PCA component V20")
    V21: float = Field(0.0, description="PCA component V21")
    V22: float = Field(0.0, description="PCA component V22")
    V23: float = Field(0.0, description="PCA component V23")
    V24: float = Field(0.0, description="PCA component V24")
    V25: float = Field(0.0, description="PCA component V25")
    V26: float = Field(0.0, description="PCA component V26")
    V27: float = Field(0.0, description="PCA component V27")
    V28: float = Field(0.0, description="PCA component V28")

    class Config:
        schema_extra = {
            "example": {
                "Time": 80.0,
                "Amount": 15.0,
                "V1": -1.359807, "V2": -0.072781, "V3": 2.536347, "V4": 1.378155,
                "V5": -0.338321, "V6": 0.462388, "V7": 0.239599, "V8": 0.098698,
                "V9": 0.363787, "V10": 0.090794, "V11": -0.551600, "V12": -0.617801,
                "V13": -0.991390, "V14": -0.311169, "V15": 1.468177, "V16": -0.470401,
                "V17": 0.207971, "V18": 0.025791, "V19": 0.403993, "V20": 0.251412,
                "V21": -0.018307, "V22": 0.277838, "V23": -0.110474, "V24": 0.066928,
                "V25": 0.128539, "V26": -0.189115, "V27": 0.133558, "V28": -0.021053
            }
        }

class FeatureExplanation(BaseModel):
    feature: str = Field(..., description="Feature name")
    shap_value: float = Field(..., description="SHAP attribution value")
    abs_shap_value: float = Field(..., description="Absolute SHAP attribution value")

class RiskPredictionResponse(BaseModel):
    risk_score: float = Field(..., description="Fraud probability score between 0.0 and 1.0")
    decision: str = Field(..., description="Risk mitigation action: APPROVE, MANUAL_REVIEW, or DECLINE")
    explanations: List[FeatureExplanation] = Field(..., description="SHAP value explaining top features")
    latency_ms: float = Field(..., description="Internal classification latency in milliseconds")

class HealthResponse(BaseModel):
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Is ML model loaded successfully")
    scaler_loaded: bool = Field(..., description="Is Scaler loaded successfully")
    best_model_name: str = Field(..., description="Algorithm used for classification")
