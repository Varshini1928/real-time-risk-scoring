import time
import os
import sys
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Ensure the root project directory is in the python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.schemas import TransactionInput, RiskPredictionResponse, HealthResponse
from api.utils import load_artifacts, preprocess_transaction, explain_prediction, load_yaml_config, get_risk_decision

# Initialize FastAPI app
app = FastAPI(
    title="Real-Time Risk Scoring Service",
    description="Production-grade real-time API for credit card transaction fraud scoring and explainability.",
    version="1.0.0"
)

# Enable CORS for the dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for artifacts
model = None
scaler = None
metadata = None
shap_background = None
config = None

@app.on_event("startup")
def startup_event():
    global model, scaler, metadata, shap_background, config
    try:
        config = load_yaml_config()
        model, scaler, metadata, shap_background = load_artifacts()
        print("Model, Scaler, and Metadata successfully loaded.")
    except Exception as e:
        print(f"Startup warning: Artifacts could not be loaded: {str(e)}")
        print("Run the training script (scripts/train.py) to generate them.")

@app.get("/health", response_model=HealthResponse)
def health():
    global model, scaler, metadata
    
    # Try loading if not loaded yet
    model_loaded = model is not None
    scaler_loaded = scaler is not None
    
    if not (model_loaded and scaler_loaded):
        try:
            startup_event()
            model_loaded = model is not None
            scaler_loaded = scaler is not None
        except Exception:
            pass
            
    model_name = "None"
    if model_loaded:
        model_name = type(model).__name__
        
    return HealthResponse(
        status="healthy" if model_loaded and scaler_loaded else "degraded",
        model_loaded=model_loaded,
        scaler_loaded=scaler_loaded,
        best_model_name=model_name
    )

@app.post("/predict", response_model=RiskPredictionResponse)
def predict(payload: TransactionInput):
    global model, scaler, metadata, shap_background, config
    
    # Check if artifacts are loaded
    if model is None or scaler is None or metadata is None:
        try:
            startup_event()
        except Exception:
            pass
        if model is None or scaler is None or metadata is None:
            raise HTTPException(
                status_code=503,
                detail="Model artifacts are not loaded. Run train.py and restart the API."
            )
            
    start_time = time.perf_counter()
    
    try:
        # Convert Pydantic payload to dict
        tx_dict = payload.dict()
        
        # Preprocess & Scale
        scaled_tx, _ = preprocess_transaction(tx_dict, metadata, scaler)
        
        # Run prediction
        prob = float(model.predict_proba(scaled_tx)[0, 1])
        
        # Get decision threshold
        decision = get_risk_decision(prob, config)
        
        # Generate SHAP explanation
        explanations_list = explain_prediction(model, scaled_tx, metadata["feature_cols"], shap_background)
        
        # Keep only top 5 features
        top_explanations = explanations_list[:5]
        
        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000
        
        return RiskPredictionResponse(
            risk_score=prob,
            decision=decision,
            explanations=top_explanations,
            latency_ms=latency_ms
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
