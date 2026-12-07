import pytest
from predictor import predict_code, predict_many, normalize

SAMPLE = "def add(a, b):\n    return a + b\n\n\nprint(add(1, 2))\n"

def test_output_schema():
    r = predict_code(SAMPLE)
    assert set(r) >= {"label", "confidence", "risk_score", "model_version", "language", "truncated", "warnings"}
    assert r["label"] in ("AI-generated", "Human-written")

def test_confidence_is_valid_probability():
    r = predict_code(SAMPLE)
    assert 0.5 <= r["confidence"] <= 1.0
    assert 0.0 <= r["risk_score"] <= 1.0

def test_label_matches_risk_score():
    r = predict_code(SAMPLE)
    assert (r["label"] == "AI-generated") == (r["risk_score"] >= 0.5)

def test_model_version_reported():
    assert predict_code(SAMPLE)["model_version"]

@pytest.mark.parametrize("bad", ["", "   \n\t", None, 123])
def test_rejects_empty_or_non_string(bad):
    with pytest.raises(ValueError):
        predict_code(bad)

def test_short_snippet_warns():
    assert predict_code("x = 1")["warnings"]

def test_long_code_flagged_truncated():
    big = "\n".join(f"x{i} = {i} * 2" for i in range(400))
    assert predict_code(big)["truncated"] is True

def test_normalize_tabs_and_fence():
    out = normalize("python\nif x:\n\tprint(1)   \n")
    assert "\t" not in out and not out.startswith("python") and "   \n" not in out

def test_normalize_is_idempotent():
    once = normalize("if x:\n\tprint(1)\n")
    assert normalize(once) == once

def test_batch_matches_single():
    a, b = predict_many([SAMPLE, SAMPLE])
    assert a == b == predict_code(SAMPLE)