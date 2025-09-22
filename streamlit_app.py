import streamlit as st
import pandas as pd, numpy as np, os, joblib
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(__file__))
DATA = os.path.join(BASE, "data", "transactions.csv")
ART = os.path.join(BASE, "artifacts")
os.makedirs(ART, exist_ok=True)

@st.cache_resource
def load_model():
    path = os.path.join(ART, "fraud_model.pkl")
    if not os.path.exists(path):
        from src.train_model import best_model  # triggers training when debugging locally
    return joblib.load(path)

@st.cache_data
def load_data():
    return pd.read_csv(DATA)

st.title("🛡️ Fraud Detection & Risk Analytics")
st.caption("Upload transactions to score risk and visualize fraud patterns.")

model = load_model()
df = load_data()
st.subheader("Sample of transactions")
st.dataframe(df.head())

st.subheader("Upload new transactions CSV (optional)")
uploaded = st.file_uploader("CSV with columns: amount, region, device, hour", type=["csv"])
if uploaded:
    new = pd.read_csv(uploaded)
else:
    new = df.sample(300, random_state=1)

proba = model.predict_proba(new)[:,1]
risk = (proba * 100).round(1)
out = new.copy()
out["fraud_probability"] = proba
out["risk_score_0_100"] = risk

st.subheader("Top suspicious transactions")
st.dataframe(out.sort_values("fraud_probability", ascending=False).head(20))

st.subheader("Risk distribution")
fig = plt.figure()
plt.hist(out["risk_score_0_100"], bins=20)
plt.xlabel("Risk score (0-100)"); plt.ylabel("Count"); plt.title("Risk Score Distribution")
st.pyplot(fig)

threshold = st.slider("Alert threshold (risk >=)", 50, 99, 80, step=1)
alerts = out[out["risk_score_0_100"] >= threshold]
st.metric("Alerts", len(alerts))
st.dataframe(alerts.head(30))

st.subheader("Business Impact (What-if)")
false_pos_cost = st.number_input("Cost per false positive review ($)", value=2.0, step=0.5)
fraud_cost = st.number_input("Avg loss per missed fraud ($)", value=120.0, step=5.0)
# Roughly estimate cost @ threshold using sample with labels if present
if "is_fraud" in df.columns:
    labeled = out.merge(df[["amount","region","device","hour","is_fraud"]].drop_duplicates(), on=["amount","region","device","hour"], how="left")
    labeled["pred"] = (labeled["risk_score_0_100"] >= threshold).astype(int)
    tp = ((labeled["pred"]==1) & (labeled["is_fraud"]==1)).sum()
    fp = ((labeled["pred"]==1) & (labeled["is_fraud"]==0)).sum()
    fn = ((labeled["pred"]==0) & (labeled["is_fraud"]==1)).sum()
    est_cost = fp*false_pos_cost + fn*fraud_cost
    st.metric("Estimated total review+loss cost", f"${est_cost:,.0f}")
    st.caption("Lower threshold reduces FN (missed fraud) but increases FP (review load). Tune to your ops capacity.")
