import os
import json

def create_notebook(filename, cells):
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"Created notebook {filename}")

def main():
    notebooks_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "notebooks")
    
    # 1. EDA Notebook
    eda_cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 01 Exploratory Data Analysis\n",
                "This notebook analyzes the credit card transaction dataset, highlighting class imbalance, feature distributions, and correlations."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "import yaml\n",
                "\n",
                "# Load config\n",
                "with open('../configs/config.yaml', 'r') as f:\n",
                "    config = yaml.safe_load(f)\n",
                "\n",
                "csv_path = os.path.join('..', config['paths']['raw_data_dir'], 'creditcard.csv')\n",
                "df = pd.read_csv(csv_path)\n",
                "df.head()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Class Imbalance Analysis"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "class_counts = df['Class'].value_counts()\n",
                "print(\"Class Counts:\\n\", class_counts)\n",
                "print(f\"Fraud Ratio: {class_counts[1] / len(df):.4%}\")\n",
                "\n",
                "plt.figure(figsize=(6, 4))\n",
                "sns.countplot(x='Class', data=df, palette='Set2')\n",
                "plt.title('Transaction Class Distribution')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Distributions of Time and Amount"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))\n",
                "\n",
                "sns.histplot(df['Time'], bins=50, kde=True, ax=ax1, color='blue')\n",
                "ax1.set_title('Transaction Time Distribution')\n",
                "\n",
                "sns.histplot(df['Amount'], bins=50, kde=True, ax=ax2, color='green')\n",
                "ax2.set_title('Transaction Amount Distribution')\n",
                "ax2.set_yscale('log') # Log scale because amount is skewed\n",
                "\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Correlation Heatmap (PCA components V1 - V28)"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "plt.figure(figsize=(12, 10))\n",
                "pca_corr = df[[f'V{i}' for i in range(1, 29)] + ['Class']].corr()\n",
                "sns.heatmap(pca_corr, cmap='coolwarm', vmin=-1, vmax=1)\n",
                "plt.title('PCA Feature Correlation with Class')\n",
                "plt.show()"
            ]
        }
    ]
    
    # 2. Model Training Notebook
    train_cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 02 Model Training & Evaluation\n",
                "This notebook trains baseline Logistic Regression, Random Forest, and XGBoost models. It uses SMOTE to balance the dataset and logs runs to MLflow."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "import yaml\n",
                "import pickle\n",
                "from sklearn.preprocessing import StandardScaler\n",
                "from sklearn.linear_model import LogisticRegression\n",
                "from sklearn.ensemble import RandomForestClassifier\n",
                "from sklearn.metrics import classification_report, precision_recall_curve, auc, confusion_matrix\n",
                "import xgboost as xgb\n",
                "from imblearn.over_sampling import SMOTE\n",
                "\n",
                "with open('../configs/config.yaml', 'r') as f:\n",
                "    config = yaml.safe_load(f)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Load and Split Data"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "train_df = pd.read_csv('../' + config['paths']['processed_data_dir'] + '/train.csv')\n",
                "test_df = pd.read_csv('../' + config['paths']['processed_data_dir'] + '/test.csv')\n",
                "\n",
                "X_train = train_df.drop(columns=['Class'])\n",
                "y_train = train_df['Class']\n",
                "X_test = test_df.drop(columns=['Class'])\n",
                "y_test = test_df['Class']\n",
                "\n",
                "print(f\"Train size: {X_train.shape}, Test size: {X_test.shape}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Fit Scaler and Scale Data"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "scaler = StandardScaler()\n",
                "X_train_scaled = scaler.fit_transform(X_train)\n",
                "X_test_scaled = scaler.transform(X_test)\n",
                "\n",
                "print(\"Mean of first feature:\", X_train_scaled.mean(axis=0)[0])\n",
                "print(\"Std of first feature:\", X_train_scaled.std(axis=0)[0])"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### SMOTE Resampling"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "smote = SMOTE(random_state=42)\n",
                "X_res, y_res = smote.fit_resample(X_train_scaled, y_train)\n",
                "print(f\"Balanced dataset sizes - Normal: {sum(y_res == 0)}, Fraud: {sum(y_res == 1)}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Model Training - XGBoost"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "model = xgb.XGBClassifier(**config['models']['xgboost'])\n",
                "model.fit(X_res, y_res)\n",
                "\n",
                "y_pred = model.predict(X_test_scaled)\n",
                "y_prob = model.predict_proba(X_test_scaled)[:, 1]\n",
                "\n",
                "print(classification_report(y_test, y_pred))\n",
                "\n",
                "cm = confusion_matrix(y_test, y_pred)\n",
                "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')\n",
                "plt.title('XGBoost Confusion Matrix')\n",
                "plt.show()"
            ]
        }
    ]
    
    # 3. SHAP Analysis Notebook
    shap_cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 03 SHAP Explainability Analysis\n",
                "This notebook runs SHAP on the trained model to show global and local feature importance explanations."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import pickle\n",
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import shap\n",
                "import yaml\n",
                "\n",
                "with open('../configs/config.yaml', 'r') as f:\n",
                "    config = yaml.safe_load(f)\n",
                "\n",
                "with open('../' + config['paths']['best_model_path'], 'rb') as f:\n",
                "    model = pickle.load(f)\n",
                "    \n",
                "with open('../' + config['paths']['shap_background_path'], 'rb') as f:\n",
                "    background = pickle.load(f)\n",
                "    \n",
                "with open('../models/scaler_metadata.pkl', 'rb') as f:\n",
                "    meta = pickle.load(f)\n",
                "    \n",
                "print(\"Model Type:\", type(model).__name__)\n",
                "print(\"Background Shape:\", background.shape)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Initialize Explainer and Compute SHAP Values"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "explainer = shap.Explainer(model, background)\n",
                "sample_data = background[:20]\n",
                "shap_values = explainer(sample_data)\n",
                "print(\"SHAP values generated successfully.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Global Summary Plot"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "plt.figure(figsize=(10, 6))\n",
                "shap.summary_plot(shap_values, sample_data, feature_names=meta['feature_cols'], show=False)\n",
                "plt.title('SHAP Feature Importance (Summary Plot)')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Local Waterfall Plot"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "plt.figure(figsize=(8, 4))\n",
                "# Check dimensions and display the first prediction waterfall\n",
                "idx = 0\n",
                "# Need to extract values for class 1 if 3D\n",
                "vals = shap_values.values\n",
                "if len(vals.shape) == 3:\n",
                "    single_shap = shap.Explanation(\n",
                "        values=vals[idx, :, 1],\n",
                "        base_values=shap_values.base_values[idx, 1],\n",
                "        data=sample_data[idx],\n",
                "        feature_names=meta['feature_cols']\n",
                "    )\n",
                "else:\n",
                "    single_shap = shap.Explanation(\n",
                "        values=vals[idx],\n",
                "        base_values=shap_values.base_values[idx],\n",
                "        data=sample_data[idx],\n",
                "        feature_names=meta['feature_cols']\n",
                "    )\n",
                "shap.waterfall_plot(single_shap, show=False)\n",
                "plt.title(f'SHAP Waterfall Explanation for Sample {idx}')\n",
                "plt.show()"
            ]
        }
    ]
    
    create_notebook(os.path.join(notebooks_dir, "01_EDA.ipynb"), eda_cells)
    create_notebook(os.path.join(notebooks_dir, "02_Model_Training.ipynb"), train_cells)
    create_notebook(os.path.join(notebooks_dir, "03_SHAP_Analysis.ipynb"), shap_cells)

if __name__ == "__main__":
    main()
