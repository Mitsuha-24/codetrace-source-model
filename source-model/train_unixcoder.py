import numpy as np, pandas as pd, torch
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, TrainingArguments, Trainer)
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

MODEL, MAXLEN = "microsoft/unixcoder-base", 256
N_TRAIN = 20_000            # pilot size; raise to the full 46k after it works
LANGS = ["python", "java", "c/c++"]

tr = pd.read_pickle("tr3.pkl").sample(N_TRAIN, random_state=0)
va = pd.read_pickle("va3.pkl")
te = pd.read_pickle("te3.pkl")
# speed: evaluate on a subsample of each
va_s = va.groupby("lang").sample(1000, random_state=0)
te_s = te.groupby("lang").sample(2000, random_state=0)

tok = AutoTokenizer.from_pretrained(MODEL)
def to_ds(d):
    ds = Dataset.from_pandas(d[["code", "label"]].rename(columns={"label": "labels"}),
                             preserve_index=False)
    return ds.map(lambda b: tok(b["code"], truncation=True, max_length=MAXLEN),
                  batched=True, remove_columns=["code"])

train_ds, va_ds, te_ds = to_ds(tr), to_ds(va_s), to_ds(te_s)

model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)
model.gradient_checkpointing_enable()

args = TrainingArguments(
    output_dir="./unixcoder_out", per_device_train_batch_size=8,
    gradient_accumulation_steps=4, per_device_eval_batch_size=16,
    learning_rate=2e-5, num_train_epochs=1, warmup_steps=40, weight_decay=0.01,
    fp16=True, eval_strategy="no", save_strategy="no", logging_steps=50,
    dataloader_num_workers=0, report_to="none")

trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                  data_collator=DataCollatorWithPadding(tok))
trainer.train()
trainer.save_model("./unixcoder_final"); tok.save_pretrained("./unixcoder_final")

def report(name, d, ds):
    logits = trainer.predict(ds).predictions
    p = torch.softmax(torch.tensor(logits), -1)[:, 1].numpy()
    y, lang = d["label"].values, d["lang"].values
    def stats(p, y):
        fpr, tpr, _ = roc_curve(y, p)
        return (f1_score(y, p > 0.5), roc_auc_score(y, p),
                tpr[np.searchsorted(fpr, 0.10)], ((p > 0.5) & (y == 0)).sum() / (y == 0).sum())
    f1, auc, t10, fp0 = stats(p, y)
    print(f"{name:5s} n={len(d):5d}  F1={f1:.3f}  AUROC={auc:.3f}  TPR@FPR10%={t10:.3f}  FPR@0.5={fp0:.3f}")
    for lg in LANGS:
        m = lang == lg
        f1, auc, t10, fp0 = stats(p[m], y[m])
        print(f"   {lg:8s} n={m.sum():5d}  F1={f1:.3f}  AUROC={auc:.3f}  TPR@FPR10%={t10:.3f}  FPR@0.5={fp0:.3f}")
    pd.DataFrame({"lang": lang, "y": y, "p": p}).to_csv(f"preds_{name}.csv", index=False)

report("val", va_s.reset_index(drop=True), va_ds)
report("test", te_s.reset_index(drop=True), te_ds)