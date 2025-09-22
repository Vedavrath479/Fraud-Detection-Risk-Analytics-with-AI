# Fraud Detection & Risk Analytics with AI

**Goal:** Detect fraudulent transactions and score risk (0–100).

## Run
```bash
pip install -r requirements.txt
python src/train_model.py
streamlit run app/streamlit_app.py
```

## Data
Synthetic `transactions.csv` with features: amount, region, device, hour, is_fraud (rate ≈ 0.057).

## Notes
- Handles class imbalance via `class_weight='balanced'`
- Explainability-friendly baseline (Logistic Regression) + robust (RandomForest)
