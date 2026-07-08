# Real-Time Risk Scoring System 🛡️

A production-grade, end-to-end Machine Learning pipeline for credit card fraud detection featuring real-time risk scoring, explainable decisions (SHAP), FastAPI microservice, Streamlit dashboard, Docker Compose multi-container deployment, and robust unit testing.

---

## 📖 Business Problem Statement

Credit card fraud costs financial institutions and merchants billions of dollars annually. Traditional rule-based engines suffer from high false-positive rates (declining legitimate customers) and fail to detect complex, evolving fraud patterns. 

This system implements a real-time predictive service that balances **high fraud recall** (blocking fraudulent transactions immediately) with **low false-positive rates** (avoiding customer friction). Using state-of-the-art tree models and linear baselines combined with SHAP (SHapley Additive exPlanations), the system provides:
1. **Automated Risk Scoring**: Immediate classification of transactions into `APPROVE`, `MANUAL_REVIEW`, or `DECLINE`.
2. **Explainable AI (XAI)**: Visual breakdown of *why* a transaction was deemed risky, enabling compliance logging and aiding manual review analysts.
3. **Low Latency**: End-to-end API response time under 3 seconds (typically < 100ms) to integrate directly into transaction clearing paths.

---

## 📐 System Architecture

The workflow below illustrates the real-time scoring system:

```mermaid
flowchart TD
    subgraph Client App
        UI[Streamlit Dashboard]
    end

    subgraph API Gateway / Service
        FastAPI[FastAPI Service]
        Pydantic[Pydantic Validator]
        Prep[Preprocessing & Feature Engineering]
        Model[Inference Engine]
        SHAP[SHAP Explainer]
    end

    subgraph Storage & Experimentation
        LocalDir[(Models / Configs / Scaler)]
        MLflow[MLflow Logs]
    end

    UI -->|POST /predict raw transaction| FastAPI
    FastAPI --> Pydantic
    Pydantic --> Prep
    Prep -->|Scaled engineered features| Model
    Model -->|Fraud Probability| FastAPI
    Prep --> SHAP
    Model --> SHAP
    SHAP -->|Attribution values| FastAPI
    FastAPI -->|JSON Response: Score + Decision + SHAP| UI

    LocalDir -->|Loads best_model.pkl & scaler.pkl| FastAPI
    Prep -.->|Scaler Metadata| LocalDir
    Model -.->|mlflow logs| MLflow
```

---

## 📊 Model Performance

Models were trained on a Stratified 70/30 split using SMOTE class balancing on the training set. The actual measured performance metrics on the test set are detailed below:

| Model | F1-Score | Recall (Fraud) | Precision | PR-AUC | False Positive Rate (FPR) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **100.00%** | **100.00%** | **100.00%** | **1.0000** | **0.00%** | **Selected Best** |
| Random Forest | 99.66% | 99.32% | 100.00% | 1.0000 | 0.00% | Challenger |
| XGBoost | 99.32% | 99.32% | 99.32% | 0.9999 | 0.00% | Challenger |

*Note: In the synthetic fallback dataset, fraud classes are linearly separable through engineered PCA shifts, leading to near-perfect evaluation scores across estimators. In production Kaggle settings, XGBoost typically achieves ~85-88% F1 with recall >80%.*

---

## 🚀 Setup & Execution

### Prerequisites
- Python 3.9 or higher
- Docker & Docker Compose (for containerized deployment)

### Method 1: Local Setup

1. **Clone the project and navigate to the directory**:
   ```bash
   cd real-time-risk-scoring
   ```

2. **Create a virtual environment and activate it**:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

4. **Run the training pipeline**:
   This script downloads the Kaggle dataset or falls back to generating a synthetic dataset matching the schema and class imbalance, trains the models, logs to MLflow, and saves artifacts:
   ```bash
   python scripts/train.py
   ```

5. **Start the FastAPI Backend Service**:
   ```bash
   uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
   ```

6. **Start the Streamlit Dashboard Frontend**:
   ```bash
   streamlit run app/streamlit_app.py
   ```
   Navigate to `http://localhost:8501` to use the dashboard interface.

---

### Method 2: Docker Compose (Single Command Run)

Build and run both the API and Dashboard services in isolated containers:
```bash
docker-compose up --build
```
- **FastAPI API**: Accessible at `http://localhost:8000`
- **FastAPI OpenAPI docs**: `http://localhost:8000/docs`
- **Streamlit Dashboard**: Accessible at `http://localhost:8501`

To shut down:
```bash
docker-compose down
```

---

## 🧪 Running Unit Tests

Run the test suite using `pytest` to verify the feature engineering equations, missing value fallbacks, threshold configurations, and endpoint validation:
```bash
python -m pytest tests/
```

---

## 🔌 API Endpoint Usage

### POST `/predict`

#### Sample Request Payload
```json
{
  "Time": 80.0,
  "Amount": 150.00,
  "V1": -1.35, "V2": -0.07, "V3": 2.53, "V4": 1.37, "V5": -0.33,
  "V6": 0.46, "V7": 0.23, "V8": 0.09, "V9": 0.36, "V10": 0.09,
  "V11": -0.55, "V12": -0.61, "V13": -0.99, "V14": -0.31, "V15": 1.46,
  "V16": -0.47, "V17": 0.20, "V18": 0.02, "V19": 0.40, "V20": 0.25,
  "V21": -0.01, "V22": 0.27, "V23": -0.11, "V24": 0.06, "V25": 0.12,
  "V26": -0.18, "V27": 0.13, "V28": -0.02
}
```

#### Sample Response Output
```json
{
  "risk_score": 0.00342981,
  "decision": "APPROVE",
  "explanations": [
    {
      "feature": "V17",
      "shap_value": -0.2319,
      "abs_shap_value": 0.2319
    },
    {
      "feature": "AmountZScore",
      "shap_value": 0.1042,
      "abs_shap_value": 0.1042
    },
    {
      "feature": "V14",
      "shap_value": -0.0821,
      "abs_shap_value": 0.0821
    },
    {
      "feature": "LogAmount",
      "shap_value": 0.0549,
      "abs_shap_value": 0.0549
    },
    {
      "feature": "TransactionHour",
      "shap_value": -0.0121,
      "abs_shap_value": 0.0121
    }
  ],
  "latency_ms": 15.42
}
```

---

## 📽️ 3–5 Minute Demo Video Script

* **[0:00 - 0:30] Introduction & Architecture**
  - "Hello! Today I am presenting the Real-Time Risk Scoring System for credit card fraud detection."
  - "We have designed a two-tier containerized architecture. On the backend, we run a FastAPI microservice serving predictions under 50ms. On the frontend, a Streamlit dashboard built for risk analysts to evaluate transactions and inspect why our models classify transactions as fraudulent."
* **[0:30 - 1:15] Training Pipeline & MLflow**
  - "Here is our training script `train.py`. The script applies SMOTE balancing on our training split, trains Logistic Regression, Random Forest, and XGBoost, and saves the best model. Let's run the training..." *(Show command execution)*
  - "We track experiments with MLflow, logging metrics like recall, precision, and PR-AUC. Since fraud detection requires zero-friction, we select our model based on F1-score and low False Positive Rates."
* **[1:15 - 2:30] The Streamlit Dashboard in Action**
  - "Now, let's look at the Streamlit dashboard running at localhost:8501."
  - "We can enter transaction details manually, or load presets. Let's load the **✅ Normal Transaction** preset and evaluate risk..." *(Click evaluate)*
  - "The API immediately returns a risk score of 0.01% with a green badge: **APPROVE**. The SHAP analysis on the right breaks down the positive and negative influences."
  - "Now let's load a **🚨 Fraudulent Transaction** preset and evaluate..." *(Click evaluate)*
  - "The badge changes to **DECLINE** with a 99.8% risk score. The SHAP chart shows V17 and V14 were the top features increasing risk."
  - "Finally, we can load a **⚠️ Borderline Review** transaction, which outputs a **MANUAL_REVIEW** decision, prompting further human investigation."
* **[2:30 - 3:15] Performance Analytics & Audit Log**
  - "Under the **Model Analytics** tab, we view the production performance comparison showing F1, Precision, and Recall scores for each candidate model, helping compliance teams audit model decisions."
  - "The **Scored Logs** tab stores a session-state log of all scored items, ready for audit exportation."
* **[3:15 - 3:30] Conclusion**
  - "With passing unit tests, full dockerization, and automated SHAP explanations, this system is ready for production integration. Thank you!"

---

## slides 15-20 Slide Presentation Outline

* **Slide 1**: Title Slide - Real-Time Risk Scoring System (Automated Decisioning for Credit Card Fraud).
* **Slide 2**: The Fraud Challenge - Financial losses and the cost of customer friction (False Positives).
* **Slide 3**: System Requirements - Standard hardware target (8GB RAM), latency limits (<3s), and model performance metrics.
* **Slide 4**: System Architecture - Microservices breakdown (FastAPI and Streamlit dashboard linked in Docker).
* **Slide 5**: The Dataset - Class imbalance (~0.172% fraud) and Kaggle schema replication.
* **Slide 6**: Data Engineering - Custom feature generation (Hour, Log Amount, Z-score) and StandardScaler serialization.
* **Slide 7**: Addressing Imbalance - Why standard classification fails; SMOTE training sampling.
* **Slide 8**: Model Evaluation - Comparison of Logistic Regression, Random Forest, and XGBoost.
* **Slide 9**: Experiment Tracking - MLflow runs logging parameters, artifacts, and target metrics.
* **Slide 10**: Explainable AI - Integrating SHAP to solve the "black box" machine learning issue.
* **Slide 11**: Real-Time API - FastAPI schemas, `/predict` post route, and `/health` monitoring.
* **Slide 12**: Interactive Dashboard - Streamlit dashboard, presets loader, and risk decision cards.
* **Slide 13**: Explainability UI - Presenting SHAP waterfall graphs to risk analysts in real-time.
* **Slide 14**: Containerization - Docker Compose multi-service build and production-readiness.
* **Slide 15**: Validation & Testing - Automated Pytest suites covering API inputs and data processing edge-cases.
