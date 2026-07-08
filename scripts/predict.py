import os
import sys
import json
import argparse
import pandas as pd

# Ensure the root project directory is in the python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.utils import load_artifacts, preprocess_transaction, explain_prediction, load_yaml_config, get_risk_decision

def parse_args():
    parser = argparse.ArgumentParser(description="Predict fraud risk for a transaction")
    parser.add_argument("--json", type=str, help="JSON string representing the transaction data")
    parser.add_argument("--time", type=float, default=100.0, help="Transaction Time")
    parser.add_argument("--amount", type=float, default=50.0, help="Transaction Amount")
    return parser.parse_args()

def main():
    args = parse_args()
    config = load_yaml_config()
    
    # Load model artifacts
    try:
        model, scaler, metadata, shap_background = load_artifacts()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please train the model first by running: python scripts/train.py")
        sys.exit(1)
        
    # Build transaction dictionary
    if args.json:
        try:
            tx = json.loads(args.json)
        except Exception as e:
            print(f"Error parsing JSON: {e}")
            sys.exit(1)
    else:
        # Generate default transaction with zeros for V1-V28
        tx = {f"V{i}": 0.0 for i in range(1, 29)}
        tx["Time"] = args.time
        tx["Amount"] = args.amount
        
    # Preprocess
    scaled_tx, df_tx = preprocess_transaction(tx, metadata, scaler)
    
    # Predict
    prob = float(model.predict_proba(scaled_tx)[0, 1])
    decision = get_risk_decision(prob, config)
    
    # Explain
    explanations = explain_prediction(model, scaled_tx, metadata["feature_cols"], shap_background)
    
    print("\n" + "="*40)
    print("      REAL-TIME RISK SCORING RESULTS")
    print("="*40)
    print(f"Transaction: Time={tx.get('Time')}, Amount={tx.get('Amount')}")
    print(f"Risk Score : {prob:.4%}")
    print(f"Decision   : {decision}")
    print("-"*40)
    print("Top Feature Contributions (SHAP):")
    for exp in explanations[:5]:
        val = exp["shap_value"]
        direction = "INCREASE RISK" if val > 0 else "DECREASE RISK"
        print(f" - {exp['feature']:<18}: {val:+.4f} ({direction})")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()
