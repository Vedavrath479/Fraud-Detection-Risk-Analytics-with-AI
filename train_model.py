import pandas as pd, numpy as np, os, joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

BASE = os.path.dirname(os.path.dirname(__file__))
DATA = os.path.join(BASE, "data", "transactions.csv")
ART = os.path.join(BASE, "artifacts")
os.makedirs(ART, exist_ok=True)

df = pd.read_csv(DATA)
X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]

num = ["amount","hour"]
cat = ["region","device"]

pre = ColumnTransformer([
    ("onehot", OneHotEncoder(handle_unknown="ignore"), cat)
], remainder="passthrough")

logreg = Pipeline([
    ("pre", pre),
    ("clf", LogisticRegression(max_iter=200, class_weight="balanced"))
])

rf = Pipeline([
    ("pre", pre),
    ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.25, stratify=y, random_state=42)

models = {"logreg": logreg, "rf": rf}
best_name, best_auc, best_model = None, -1, None
for name, m in models.items():
    m.fit(X_train, y_train)
    proba = m.predict_proba(X_test)[:,1]
    auc_roc = roc_auc_score(y_test, proba)
    pr, rc, _ = precision_recall_curve(y_test, proba)
    auc_pr = auc(rc, pr)
    print(f"{name}: AUC-ROC={auc_roc:.3f}, AUC-PR={auc_pr:.3f}")
    if auc_roc > best_auc:
        best_auc, best_name, best_model = auc_roc, name, m

joblib.dump(best_model, os.path.join(ART, "fraud_model.pkl"))
print("Saved best model:", best_name, "AUC-ROC:", round(best_auc,3))
