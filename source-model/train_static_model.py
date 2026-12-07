import numpy as np, pandas as pd, joblib, xgboost as xgb
from sklearn.metrics import roc_auc_score
from static_features import extract_vector, FEATURES

tr, va, te = (pd.read_pickle(f"{n}3.pkl") for n in ("tr", "va", "te"))

def X_of(d):
    return np.array([extract_vector(c, l) for c, l in zip(d.code, d.lang)], dtype=float)

print("extracting features (a minute or two)...")
Xtr, Xva, Xte = X_of(tr), X_of(va), X_of(te)

model = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, eval_metric="logloss")
model.fit(Xtr, tr.label.values)

for name, X, d in [("val", Xva, va), ("test", Xte, te)]:
    p = model.predict_proba(X)[:, 1]
    print(f"{name}: AUROC={roc_auc_score(d.label, p):.3f}")
    for lg in ["python", "java", "c/c++"]:
        m = (d.lang == lg).values
        print(f"   {lg:8s} AUROC={roc_auc_score(d.label.values[m], p[m]):.3f}")

joblib.dump({"model": model, "features": FEATURES}, "static_model.joblib")
print("saved static_model.joblib")