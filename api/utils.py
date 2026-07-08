import os
import pickle
import yaml
import numpy as np
import pandas as pd
import shap
from sklearn.preprocessing import StandardScaler

# Cache for models and scalers to prevent reloading on every API call
_cache = {}

def load_yaml_config():
    config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "configs", "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def load_artifacts():
    """Load model, scaler, and metadata, using local cache."""
    if "model" in _cache:
        return _cache["model"], _cache["scaler"], _cache["metadata"], _cache["shap_background"]
        
    config = load_yaml_config()
    
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(base_dir, config["paths"]["best_model_path"])
    scaler_path = os.path.join(base_dir, config["paths"]["scaler_path"])
    metadata_path = os.path.join(base_dir, config["paths"]["model_dir"], "scaler_metadata.pkl")
    shap_background_path = os.path.join(base_dir, config["paths"]["shap_background_path"])
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path) or not os.path.exists(metadata_path):
        raise FileNotFoundError("Model or Scaler files not found. Please run train.py first.")
        
    with open(model_path, "rb") as f:
        model = pickle.load(f)
        
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
        
    with open(metadata_path, "rb") as f:
        metadata = pickle.load(f)
        
    # Load SHAP background if it exists
    shap_background = None
    if os.path.exists(shap_background_path):
        with open(shap_background_path, "rb") as f:
            shap_background = pickle.load(f)
            
    _cache["model"] = model
    _cache["scaler"] = scaler
    _cache["metadata"] = metadata
    _cache["shap_background"] = shap_background
    
    return model, scaler, metadata, shap_background

def preprocess_transaction(raw_tx: dict, metadata: dict, scaler: StandardScaler):
    """
    Applies feature engineering and scaling to a single raw transaction.
    raw_tx: dictionary containing original transaction fields.
    """
    amount_mean = metadata["amount_mean"]
    amount_std = metadata["amount_std"]
    feature_cols = metadata["feature_cols"]
    
    # 1. Feature Engineering
    tx_eng = raw_tx.copy()
    
    # Fill in defaults if any field is missing
    if "Time" not in tx_eng:
        tx_eng["Time"] = 0.0
    if "Amount" not in tx_eng:
        tx_eng["Amount"] = 0.0
        
    tx_eng["TransactionHour"] = (tx_eng["Time"] // 3600) % 24
    tx_eng["LogAmount"] = np.log1p(tx_eng["Amount"])
    tx_eng["AmountZScore"] = (tx_eng["Amount"] - amount_mean) / (amount_std + 1e-9)
    
    # Ensure all required features are present
    df_tx = pd.DataFrame([tx_eng])
    
    # Select columns in exact order
    df_tx_aligned = df_tx[feature_cols]
    
    # 2. Scale features
    scaled_tx = scaler.transform(df_tx_aligned)
    return scaled_tx, df_tx_aligned

def explain_prediction(model, scaled_tx, feature_names, shap_background=None):
    """
    Computes SHAP feature attributions for a single prediction.
    """
    try:
        # Determine the appropriate SHAP Explainer
        if shap_background is not None:
            explainer = shap.Explainer(model, shap_background)
        else:
            explainer = shap.Explainer(model)
            
        shap_values = explainer(scaled_tx)
        
        # Extract features and their scores
        # shap_values can be 2D (samples, features) or 3D (samples, features, classes)
        # We need the values for Class 1 (fraud)
        values = shap_values.values
        
        if len(values.shape) == 3:
            # e.g., RandomForestClassifier
            values = values[0, :, 1]
        elif len(values.shape) == 2:
            values = values[0, :]
        else:
            values = values
            
        # Match with feature names
        explanations = []
        for name, val in zip(feature_names, values):
            explanations.append({
                "feature": name,
                "shap_value": float(val),
                "abs_shap_value": float(abs(val))
            })
            
        # Sort by absolute impact descending
        explanations = sorted(explanations, key=lambda x: x["abs_shap_value"], reverse=True)
        return explanations
    except Exception as e:
        print(f"SHAP explanation failed: {str(e)}")
        # Fallback to model's feature importance or empty list
        return []

def get_risk_decision(risk_score: float, config: dict):
    """Classifies a risk score into a decision based on threshold configuration."""
    thresholds = config["thresholds"]
    if risk_score >= thresholds["decline"]:
        return "DECLINE"
    elif risk_score >= thresholds["manual_review"]:
        return "MANUAL_REVIEW"
    else:
        return "APPROVE"
