# make_scores.py: join saved neural preds with static-model scores (same row order)
import numpy as np, pandas as pd, joblib
from static_features import extract_vector

model = joblib.load("static_model.joblib")["model"]

def build(pkl, preds_csv):
    d = pd.read_pickle(pkl).reset_index(drop=True)
    p = pd.read_csv(preds_csv)
    assert len(d) == len(p) and (d.label.values == p.y.values).all() \
        and (d.lang.values == p.lang.values).all(), f"row mismatch: {pkl} vs {preds_csv}"
    X = np.array([extract_vector(c, l) for c, l in zip(d.code, d.lang)], dtype=float)
    return pd.DataFrame({"language": d.lang.values, "label": d.label.values,
                         "p_neural": p.p.values,
                         "p_static": model.predict_proba(X)[:, 1]})

build("te3.pkl", "preds_full_test.csv").to_csv("scores.csv", index=False)
build("va3.pkl", "preds_full_val.csv").to_csv("scores_val.csv", index=False)
print("saved scores.csv (test, 24000 rows) and scores_val.csv")