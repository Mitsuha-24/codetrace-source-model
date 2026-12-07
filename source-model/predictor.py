"""predictor.py: source-code classifier inference (FR-28, FR-29, FR-31)."""
import os, re
import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR     = os.environ.get("CODETRACE_MODEL_DIR", "./unixcoder_full")
MODEL_VERSION = os.environ.get("CODETRACE_MODEL_VERSION", "unixcoder-full-v1")
DEVICE        = os.environ.get("CODETRACE_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD     = float(os.environ.get("CODETRACE_THRESHOLD", "0.5"))   # neural-only fallback
FUSION_PATH   = os.environ.get("CODETRACE_FUSION", "./fusion.joblib")
STATIC_PATH   = os.environ.get("CODETRACE_STATIC", "./static_model.joblib")
MAXLEN        = 256
AI_LABEL      = 1            # label 1 = AI-generated in AICD-Bench T1 (checked on samples)
SUPPORTED     = {"python", "java", "c/c++"}

# ---------- preprocessing: must match what the model was trained on ----------
FENCE_START = re.compile(r"^\s*(```[a-zA-Z]*|python)\s*\n", re.IGNORECASE)
FENCE_END   = re.compile(r"\n\s*```\s*$")

def normalize(code: str) -> str:
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    code = FENCE_START.sub("", code, count=1)
    code = FENCE_END.sub("", code)
    code = code.expandtabs(4)
    code = "\n".join(l.rstrip() for l in code.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", code).strip() + "\n"

def guess_lang(c: str) -> str:   # crude heuristic, for reporting/warnings only
    if "<?php" in c: return "php"
    if "#include" in c or "std::" in c or "cout" in c: return "c/c++"
    if "using System" in c or "Console.Write" in c: return "c#"
    if "package main" in c or re.search(r"\bfunc \w+\(", c): return "go"
    if "fn main" in c or "let mut" in c: return "rust"
    if "public class" in c or "System.out" in c or "import java" in c: return "java"
    if "console.log" in c or "function " in c or "=>" in c: return "js/ts"
    if re.search(r"^\s*def \w+\(.*\):", c, re.M) or "print(" in c or "input()" in c: return "python"
    return "other"

# ---------- neural model loading (lazy, once) ----------
_tok = _model = None
def _load():
    global _tok, _model
    if _model is None:
        _tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE).eval()
    return _tok, _model

# ---------- fusion (neural + static surrogate, calibrated threshold) ----------
_fusion = _static = None
def _load_fusion():
    global _fusion, _static
    if _fusion is None and os.path.exists(FUSION_PATH):
        _fusion = joblib.load(FUSION_PATH)
        _static = joblib.load(STATIC_PATH)["model"]
    return _fusion, _static

def _logit(p, eps=1e-6):
    p = min(max(p, eps), 1 - eps)
    return float(np.log(p / (1 - p)))

def fused_risk(n, lang, p_neural):
    """(risk, p_static) or None. risk >= 0.5 means 'flagged' at the calibrated FPR point."""
    from static_features import extract_vector      # lazy import: avoids circular import
    fusion, static = _load_fusion()
    if fusion is None or lang not in fusion["languages"]:
        return None
    p_static = float(static.predict_proba(np.array([extract_vector(n, lang)], dtype=float))[0, 1])
    row = {"z_n": _logit(p_neural), "z_s": _logit(p_static)}
    row.update({f"lang_{l}": int(l == lang) for l in fusion["languages"]})
    d = float(fusion["lr"].decision_function(pd.DataFrame([row])[fusion["features"]])[0])
    return float(1 / (1 + np.exp(-(d - fusion["threshold"])))), p_static

# ---------- inference ----------
def predict_many(codes, batch_size=16):
    tok, model = _load()
    results = []
    for i in range(0, len(codes), batch_size):
        raw = codes[i:i + batch_size]
        norm = [normalize(c) for c in raw]
        enc = tok(norm, truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            if DEVICE == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(**enc).logits
            else:
                logits = model(**enc).logits
        p_ai = torch.softmax(logits.float(), dim=-1)[:, AI_LABEL].cpu().tolist()

        for c, n, p in zip(raw, norm, p_ai):
            lang = guess_lang(n)
            fused = fused_risk(n, lang, p)
            if fused:
                risk, p_static = fused
                is_ai = risk >= 0.5
            else:                                   # unsupported language or no fusion file
                risk, p_static = p, None
                is_ai = p >= THRESHOLD

            n_tokens = len(tok(n, truncation=False)["input_ids"])
            warnings = []
            if len(n.strip().split("\n")) < 5 or len(n) < 80:
                warnings.append("Very short snippet: prediction is unreliable.")
            if lang not in SUPPORTED:
                warnings.append(f"Language '{lang}' is outside the training set (Python/Java/C++).")
            if n_tokens > MAXLEN:
                warnings.append(f"Only the first {MAXLEN} tokens were analysed.")

            if not fused:
                verdict = "Inconclusive: no calibrated score for this language"
            elif risk >= 0.5:
                verdict = "Flagged: likely AI-generated"
            elif risk >= 0.25:
                verdict = "Inconclusive: some AI indicators"
            else:
                verdict = "Not flagged"

            results.append({
                "label": "AI-generated" if is_ai else "Human-written",
                "verdict": verdict,
                "confidence": round(risk if is_ai else 1 - risk, 4),
                "risk_score": round(risk, 4),
                "neural_score": round(p, 4),
                "static_score": None if p_static is None else round(p_static, 4),
                "scoring": "fusion" if fused else "neural-only",
                "model_version": MODEL_VERSION,
                "language": lang,
                "truncated": n_tokens > MAXLEN,
                "warnings": warnings,
            })
    return results

def predict_code(code: str) -> dict:
    if not isinstance(code, str) or not code.strip():
        raise ValueError("code must be a non-empty string")
    return predict_many([code])[0]

if __name__ == "__main__":
    import sys, json
    if len(sys.argv) > 1:
        src = open(sys.argv[1], encoding="utf-8", errors="ignore").read()
        print(json.dumps(predict_code(src), indent=2))
    else:
        demos = {
            "human-ish": "n = int(input())\na = list(map(int, input().split()))\ns = 0\nfor x in a:\n\tif x % 2 == 0: s += x\nprint(s)\n",
            "ai-ish": ('def sum_of_even_numbers(numbers):\n    """Return the sum of all even numbers in the list."""\n'
                       '    # Initialize the running total\n    total = 0\n    for number in numbers:\n'
                       '        if number % 2 == 0:\n            total += number\n    return total\n\n\n'
                       'if __name__ == "__main__":\n    print(sum_of_even_numbers([1, 2, 3, 4]))\n'),
        }
        for name, c in demos.items():
            print(name, json.dumps(predict_code(c)))