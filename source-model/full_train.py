import os, json, numpy as np, pandas as pd, torch
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, TrainingArguments, Trainer)
from transformers.trainer_utils import get_last_checkpoint
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

MODEL, MAXLEN = "microsoft/unixcoder-base", 256
OUT, FINAL = "./unixcoder_full_run", "./unixcoder_full"
LANGS = ["python", "java", "c/c++"]

tr = pd.read_pickle("tr3.pkl").sample(frac=1, random_state=0).reset_index(drop=True)
va = pd.read_pickle("va3.pkl").reset_index(drop=True)
te = pd.read_pickle("te3.pkl").reset_index(drop=True)
print("sizes train/val/test:", len(tr), len(va), len(te))

tok = AutoTokenizer.from_pretrained(MODEL)

def to_ds(d):
    ds = Dataset.from_pandas(d[["code", "label"]].rename(columns={"label": "labels"}),
                             preserve_index=False)
    return ds.map(lambda b: tok(b["code"], truncation=True, max_length=MAXLEN),
                  batched=True, remove_columns=["code"])

train_ds, va_ds, te_ds = to_ds(tr), to_ds(va), to_ds(te)

model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)
model.gradient_checkpointing_enable()

args = TrainingArguments(
    output_dir=OUT,
    per_device_train_batch_size=8, gradient_accumulation_steps=4,   # effective batch 32
    per_device_eval_batch_size=16,
    learning_rate=2e-5, num_train_epochs=2, warmup_steps=175, weight_decay=0.01,
    fp16=True,
    eval_strategy="no",
    save_strategy="steps", save_steps=500, save_total_limit=2,       # checkpoints for resume
    logging_steps=50, dataloader_num_workers=0, report_to="none")

trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                  data_collator=DataCollatorWithPadding(tok))

last = get_last_checkpoint(OUT) if os.path.isdir(OUT) else None
print("resuming from:", last)
trainer.train(resume_from_checkpoint=last)

trainer.save_model(FINAL)
tok.save_pretrained(FINAL)
print("model saved to", FINAL)

def stats(p, y):
    fpr, tpr, _ = roc_curve(y, p)
    return dict(f1=f1_score(y, p > 0.5), auroc=roc_auc_score(y, p),
                tpr_at_fpr10=float(tpr[np.searchsorted(fpr, 0.10)]),
                fpr_at_0_5=float(((p > 0.5) & (y == 0)).sum() / (y == 0).sum()))

results = {}
def report(name, d, ds):
    logits = trainer.predict(ds).predictions
    p = torch.softmax(torch.tensor(logits), -1)[:, 1].numpy()
    y, lang = d["label"].values, d["lang"].values
    results[name] = {"overall": stats(p, y)}
    s = results[name]["overall"]
    print(f"{name:5s} n={len(d):5d}  F1={s['f1']:.3f}  AUROC={s['auroc']:.3f}  "
          f"TPR@FPR10%={s['tpr_at_fpr10']:.3f}  FPR@0.5={s['fpr_at_0_5']:.3f}")
    for lg in LANGS:
        m = lang == lg
        s = stats(p[m], y[m]); results[name][lg] = s
        print(f"   {lg:8s} n={m.sum():5d}  F1={s['f1']:.3f}  AUROC={s['auroc']:.3f}  "
              f"TPR@FPR10%={s['tpr_at_fpr10']:.3f}  FPR@0.5={s['fpr_at_0_5']:.3f}")
    pd.DataFrame({"lang": lang, "y": y, "p": p}).to_csv(f"preds_full_{name}.csv", index=False)

report("val", va, va_ds)
report("test", te, te_ds)
json.dump(results, open("results_full.json", "w"), indent=2)
print("DONE. results saved to results_full.json")