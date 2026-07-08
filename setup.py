from setuptools import setup, find_packages

setup(
    name="real-time-risk-scoring",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "fastapi",
        "uvicorn",
        "streamlit",
        "pandas",
        "numpy",
        "scikit-learn",
        "xgboost",
        "imbalanced-learn",
        "shap",
        "mlflow",
        "pyyaml",
        "requests",
        "matplotlib",
        "seaborn",
        "pydantic"
    ],
    python_requires=">=3.9",
)
