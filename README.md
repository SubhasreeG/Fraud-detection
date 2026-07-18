# Fraud Detection App

A machine learning web app that predicts whether a financial transaction is fraudulent, built with a Logistic Regression model trained on a 6M+ row fraud transactions dataset.

**Live app:** [https://fraud-detection-subhasreeg.streamlit.app/](https://fraud-detection-subhasreeg.streamlit.app/)

## What it does
Enter transaction details (type, amount, sender/receiver balances before and after) and the app predicts if the transaction is likely fraudulent.

## Tech stack
- Python
- scikit-learn (Logistic Regression, class-balanced)
- Streamlit (web app / UI)
- pandas

## Dataset
[Fraud Detection Dataset](https://www.kaggle.com/datasets/amanalisiddiqui/fraud-detection-dataset?resource=download) — 6M+ transaction records with a ~0.13% fraud rate. Download separately from Kaggle if you want to run the training notebook yourself.

## How it was built
- EDA on transaction types, fraud rate by type, amount distribution, and balance changes
- Feature engineering: dropped identifier columns (`nameOrig`, `nameDest`, `isFlaggedFraud`) and the `step` column (found to be non-time-dependent for this use case)
- Preprocessing: `StandardScaler` for numeric features, `OneHotEncoder` for transaction type
- Model: Logistic Regression with `class_weight="balanced"` to handle the heavy class imbalance
- Exported the full pipeline with `joblib` and served predictions through a Streamlit form

## Credit
Built by following [Fraud Detection Using Machine Learning – Full Python Data Science Project](https://www.youtube.com/watch?v=4Od5_z28iIE) as a tutorial. I coded along, trained the model on my own machine, and independently handled deployment to Streamlit Community Cloud and GitHub.

## Run it locally
```bash
pip install -r requirements.txt
streamlit run fraud_detection.py
```

## Files
- `fraud_detection.py` — Streamlit app
- `fraud_detection_pipeline.pkl` — trained model
- `analysis_model.ipynb` — EDA and model training notebook
