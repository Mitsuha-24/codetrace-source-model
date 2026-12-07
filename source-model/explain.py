"""explain.py: SHAP explanation for the static-feature model (FR-34, FR-35)."""
import joblib, numpy as np, shap
from static_features import extract, FEATURES, DESCRIPTIONS
from predictor import guess_lang, normalize

_b = {}
def _load():
    if not _b:
        bundle = joblib.load("static_model.joblib")
        _b["model"] = bundle["model"]
        _b["explainer"] = shap.TreeExplainer(bundle["model"])
    return _b

def explain_code(code, top_k=5):
    b = _load()
    lang = guess_lang(normalize(code))
    feats = extract(code, lang)
    x = np.array([[feats[k] for k in FEATURES]], dtype=float)
    sv = b["explainer"].shap_values(x)
    if isinstance(sv, list):          # some shap versions return one array per class
        sv = sv[1]
    sv = np.asarray(sv)[0]
    order = np.argsort(-np.abs(sv))[:top_k]
    factors = [{
        "feature": FEATURES[i],
        "description": DESCRIPTIONS[FEATURES[i]],
        "value": round(float(x[0, i]), 3),
        "shap": round(float(sv[i]), 4),
        "pushes_toward": "AI-generated" if sv[i] > 0 else "Human-written",
    } for i in order]
    return {"static_score": round(float(b["model"].predict_proba(x)[0, 1]), 4),
            "language": lang, "factors": factors,
            "note": "Explanation comes from a code-metrics surrogate model, not from the neural classifier."}

if __name__ == "__main__":
    import json
    demo = ('def sum_of_even_numbers(numbers):\n    """Return the sum of all even numbers."""\n'
            '    # Initialize the running total\n    total = 0\n    for number in numbers:\n'
            '        if number % 2 == 0:\n            total += number\n    return total\n')
    print(json.dumps(explain_code(demo), indent=2))