import os
import sys
import pickle
import yaml
import zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, precision_recall_curve, auc
import xgboost as xgb
from imblearn.over_sampling import SMOTE
import mlflow
import mlflow.sklearn
import mlflow.xgboost

# Ensure the root project directory is in the python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def load_config():
    config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "configs", "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def download_or_generate_data(config):
    raw_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), config["paths"]["raw_data_dir"])
    os.makedirs(raw_dir, exist_ok=True)
    csv_path = os.path.join(raw_dir, "creditcard.csv")
    
    if os.path.exists(csv_path):
        print(f"Dataset already exists at {csv_path}. Loading...")
        return pd.read_csv(csv_path)

    # Attempt to download via Kaggle API
    print("Attempting to download Credit Card Fraud Detection dataset from Kaggle...")
    try:
        # Check for kaggle credentials
        if "KAGGLE_USERNAME" in os.environ or os.path.exists(os.path.expanduser("~/.kaggle/kaggle.json")):
            from kaggle.api.kaggle_api_extended import KaggleApi
            api = KaggleApi()
            api.authenticate()
            api.dataset_download_files("mlg-ulb/creditcardfraud", path=raw_dir, unzip=True)
            print("Successfully downloaded dataset from Kaggle.")
            return pd.read_csv(csv_path)
        else:
            print("Kaggle credentials not found in environment or ~/.kaggle/kaggle.json.")
            raise FileNotFoundError("No credentials")
    except Exception as e:
        print(f"Kaggle download failed or skipped ({str(e)}). Generating synthetic dataset...")
        
        # Generate synthetic dataset mimicking the Kaggle Credit Card Fraud dataset
        np.random.seed(42)
        n_samples = 284807
        n_fraud = 492
        n_normal = n_samples - n_fraud
        
        print(f"Generating {n_samples} samples ({n_normal} normal, {n_fraud} fraud, ratio: 0.172%)...")
        
        # Time distribution (seconds over two days: 0 to 172792)
        time_normal = np.random.uniform(0, 172792, n_normal)
        time_fraud = np.random.uniform(0, 172792, n_fraud)
        
        # PCA components V1 to V28
        # Normally distributed. For normal transactions: mean=0, std=1.
        # For fraud transactions: shift means of some important features (V1, V3, V4, V10, V12, V14, V17)
        # to make it learnable.
        v_normal = np.random.normal(0, 1.0, size=(n_normal, 28))
        v_fraud = np.random.normal(0, 1.0, size=(n_fraud, 28))
        
        # V1: fraud mean -2
        v_fraud[:, 0] = np.random.normal(-2.0, 1.5, n_fraud)
        # V2: fraud mean 1.5
        v_fraud[:, 1] = np.random.normal(1.5, 1.2, n_fraud)
        # V3: fraud mean -3
        v_fraud[:, 2] = np.random.normal(-3.0, 1.8, n_fraud)
        # V4: fraud mean 2.5
        v_fraud[:, 3] = np.random.normal(2.5, 1.3, n_fraud)
        # V10: fraud mean -3
        v_fraud[:, 9] = np.random.normal(-3.0, 1.6, n_fraud)
        # V12: fraud mean -4
        v_fraud[:, 11] = np.random.normal(-4.0, 1.5, n_fraud)
        # V14: fraud mean -4.5
        v_fraud[:, 13] = np.random.normal(-4.5, 1.4, n_fraud)
        # V17: fraud mean -5
        v_fraud[:, 16] = np.random.normal(-5.0, 1.5, n_fraud)
        
        # Amount distribution (Log-normal)
        amount_normal = np.random.lognormal(mean=3.0, sigma=1.2, size=n_normal)
        amount_fraud = np.random.lognormal(mean=4.5, sigma=1.0, size=n_fraud)
        
        # Assemble DataFrames
        df_normal = pd.DataFrame(v_normal, columns=[f"V{i}" for i in range(1, 29)])
        df_normal["Time"] = time_normal
        df_normal["Amount"] = amount_normal
        df_normal["Class"] = 0
        
        df_fraud = pd.DataFrame(v_fraud, columns=[f"V{i}" for i in range(1, 29)])
        df_fraud["Time"] = time_fraud
        df_fraud["Amount"] = amount_fraud
        df_fraud["Class"] = 1
        
        df = pd.concat([df_normal, df_fraud], ignore_index=True)
        # Shuffle
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # Save to CSV
        df.to_csv(csv_path, index=False)
        print(f"Synthetic dataset saved to {csv_path}.")
        return df

def main():
    config = load_config()
    
    # 1. Load data
    df = download_or_generate_data(config)
    
    # Handle missing values (if any)
    if df.isnull().values.any():
        print("Handling missing values...")
        df = df.fillna(df.median())
        
    # Split into train-test stratified
    X = df.drop(columns=["Class"])
    y = df["Class"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    
    # 2. Feature Engineering
    # Calculate global parameters on training set to prevent leakage
    amount_mean = X_train["Amount"].mean()
    amount_std = X_train["Amount"].std()
    
    print(f"Training set Amount Mean: {amount_mean:.2f}, Std: {amount_std:.2f}")
    
    def engineer_features(data):
        d = data.copy()
        # Hour of transaction
        d["TransactionHour"] = (d["Time"] // 3600) % 24
        # Log transformed amount
        d["LogAmount"] = np.log1p(d["Amount"])
        # Amount Z-score
        d["AmountZScore"] = (d["Amount"] - amount_mean) / (amount_std + 1e-9)
        return d

    X_train_eng = engineer_features(X_train)
    X_test_eng = engineer_features(X_test)
    
    feature_cols = [c for c in X_train_eng.columns]
    print(f"Total features: {len(feature_cols)} (Original: {X_train.shape[1]}, Engineered: 3)")
    
    # Save processed datasets
    processed_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), config["paths"]["processed_data_dir"])
    os.makedirs(processed_dir, exist_ok=True)
    
    train_processed = X_train_eng.copy()
    train_processed["Class"] = y_train
    test_processed = X_test_eng.copy()
    test_processed["Class"] = y_test
    
    train_processed.to_csv(os.path.join(processed_dir, "train.csv"), index=False)
    test_processed.to_csv(os.path.join(processed_dir, "test.csv"), index=False)
    print(f"Processed data saved to {processed_dir}")
    
    # 3. Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_eng)
    X_test_scaled = scaler.transform(X_test_eng)
    
    # Save scaler and scaler metadata
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), config["paths"]["model_dir"])
    os.makedirs(model_dir, exist_ok=True)
    
    scaler_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), config["paths"]["scaler_path"])
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
        
    scaler_metadata_path = os.path.join(model_dir, "scaler_metadata.pkl")
    with open(scaler_metadata_path, "wb") as f:
        pickle.dump({
            "amount_mean": amount_mean,
            "amount_std": amount_std,
            "feature_cols": feature_cols
        }, f)
    print("Scaler and metadata saved.")
    
    # 4. SMOTE balancing (on training only)
    print("Applying SMOTE to balance the training set...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
    print(f"Resampled training set shape: {X_train_res.shape}, positive cases: {sum(y_train_res)}")
    
    # Set up MLflow
    mlflow.set_experiment("Real-Time Fraud Detection")
    
    best_f1 = 0
    best_model = None
    best_model_name = ""
    
    # Define models to train
    models = {
        "LogisticRegression": LogisticRegression(**config["models"]["logistic_regression"]),
        "RandomForest": RandomForestClassifier(**config["models"]["random_forest"]),
        "XGBoost": xgb.XGBClassifier(**config["models"]["xgboost"])
    }
    
    # Train and evaluate models
    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            print(f"Training {name}...")
            model.fit(X_train_res, y_train_res)
            
            # Predict
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)[:, 1]
            
            # Evaluate metrics on positive class (Class 1)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            
            # PR-AUC
            prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)
            pr_auc = auc(rec_curve, prec_curve)
            
            # False Positive Rate
            # FPR = FP / (FP + TN)
            tn = ((y_pred == 0) & (y_test == 0)).sum()
            fp = ((y_pred == 1) & (y_test == 0)).sum()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            
            print(f"{name} Results - F1: {f1:.4f}, Recall: {recall:.4f}, Precision: {precision:.4f}, PR-AUC: {pr_auc:.4f}, FPR: {fpr:.4f}")
            
            # Log params
            params = model.get_params() if not isinstance(model, xgb.XGBClassifier) else model.get_xgb_params()
            for p_name, p_val in params.items():
                if isinstance(p_val, (int, float, str, bool)):
                    mlflow.log_param(p_name, p_val)
                    
            # Log metrics
            mlflow.log_metric("precision", precision)
            mlflow.log_metric("recall", recall)
            mlflow.log_metric("f1_score", f1)
            mlflow.log_metric("pr_auc", pr_auc)
            mlflow.log_metric("fpr", fpr)
            
            # Log models
            try:
                if name == "XGBoost":
                    mlflow.xgboost.log_model(model, "model")
                else:
                    mlflow.sklearn.log_model(model, "model")
            except Exception as e:
                print(f"Warning: Could not log model to MLflow: {str(e)}")
                
            # Log best model based on F1
            if f1 > best_f1:
                best_f1 = f1
                best_model = model
                best_model_name = name
                best_metrics = {
                    "best_model_name": name,
                    "f1": float(f1),
                    "precision": float(precision),
                    "recall": float(recall),
                    "pr_auc": float(pr_auc),
                    "fpr": float(fpr)
                }
                
    print(f"\nBest Model selected: {best_model_name} with F1: {best_f1:.4f}")
    
    # Save the best model and metrics
    best_model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), config["paths"]["best_model_path"])
    with open(best_model_path, "wb") as f:
        pickle.dump(best_model, f)
    print(f"Best model saved to {best_model_path}")
    
    import json
    metrics_path = os.path.join(model_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(best_metrics, f, indent=4)
    print(f"Best model metrics saved to {metrics_path}")
    
    # 5. Save background dataset for SHAP explainability
    # Use a small balanced sample of 100 observations from the training set
    print("Saving background dataset for SHAP explainer...")
    normal_samples = X_train_scaled[y_train == 0]
    fraud_samples = X_train_scaled[y_train == 1]
    
    # Select 50 normal and 50 fraud samples if available, else standard random choice
    np.random.seed(42)
    n_norm_sel = min(50, len(normal_samples))
    n_frd_sel = min(50, len(fraud_samples))
    
    norm_idx = np.random.choice(len(normal_samples), n_norm_sel, replace=False)
    frd_idx = np.random.choice(len(fraud_samples), n_frd_sel, replace=False)
    
    shap_background = np.vstack([
        normal_samples[norm_idx],
        fraud_samples[frd_idx]
    ])
    
    shap_background_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), config["paths"]["shap_background_path"])
    with open(shap_background_path, "wb") as f:
        pickle.dump(shap_background, f)
    print(f"SHAP background dataset of shape {shap_background.shape} saved to {shap_background_path}.")

if __name__ == "__main__":
    main()
