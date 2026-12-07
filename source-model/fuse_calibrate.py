# fuse_calibrate.py
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve

TARGET_FPR = 0.10
df = pd.read_csv("scores.csv")

def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))

df["z_n"], df["z_s"] = logit(df.p_neural), logit(df.p_static)
langs = sorted(df.language.unique())
for l in langs:
    df[f"lang_{l}"] = (df.language == l).astype(int)
FEATS = ["z_n", "z_s"] + [f"lang_{l}" for l in langs]

# split: fit/threshold on one half, report on the other (never report on what you tuned on)
cal, ev = train_test_split(
    df, test_size=0.5, random_state=42,
    stratify=df.language + "_" + df.label.astype(str))

def thr_at_fpr(y, s, target=TARGET_FPR):
    fpr, _, thr = roc_curve(y, s)
    return thr[np.where(fpr <= target)[0][-1]]

def report(name, d, s, t):
    y, pred = d.label.values, s >= t
    print(f"{name:14s} AUROC={roc_auc_score(y, s):.3f}  "
          f"TPR={pred[y == 1].mean():.3f}  FPR={pred[y == 0].mean():.3f}")

lr = LogisticRegression(C=1.0, max_iter=1000).fit(cal[FEATS], cal.label)
scores = {
    "neural":  (cal.p_neural.values, ev.p_neural.values),
    "static":  (cal.p_static.values, ev.p_static.values),
    "fusion":  (lr.decision_function(cal[FEATS]), lr.decision_function(ev[FEATS])),
}

print(f"--- eval half, threshold set for FPR<={TARGET_FPR} on cal half ---")
for name, (s_cal, s_ev) in scores.items():
    t = thr_at_fpr(cal.label.values, s_cal)
    report(name, ev, s_ev, t)

t_f = thr_at_fpr(cal.label.values, scores["fusion"][0])
print("--- fusion per language ---")
for l in langs:
    m = (ev.language == l).values
    report(l, ev[m], scores["fusion"][1][m], t_f)

joblib.dump({"lr": lr, "features": FEATS, "languages": langs,
             "threshold": float(t_f), "target_fpr": TARGET_FPR}, "fusion.joblib")
print("saved fusion.joblib")