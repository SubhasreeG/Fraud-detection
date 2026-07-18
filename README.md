# Fraud Detection App

A machine learning web app that predicts whether a financial transaction is fraudulent, built with a Logistic Regression model trained on the PaySim synthetic fraud dataset.

**Live app:** [https://fraud-detection-subhasreeg.streamlit.app/](https://fraud-detection-subhasreeg.streamlit.app/)

## What it does
Enter transaction details (type, amount, sender/receiver balances before and after) and the app predicts if the transaction is likely fraudulent.

## Tech stack
- Python
- scikit-learn (Logistic Regression, class-balanced)
- Streamlit (web app / UI)
- pandas

## Dataset
[Fraud Detection Dataset](https://www.kaggle.com/datasets/amanalisiddiqui/fraud-detection-dataset?resource=download) — download separately from Kaggle if you want to run the training notebook yourself.

## Run it locally
```bash
pip install -r requirements.txt
streamlit run fraud_detection.py
```

## Files
- `fraud_detection.py` — Streamlit app
- `fraud_detection_pipeline.pkl` — trained model
- `analysis_model.ipynb` — EDA and model training notebook
