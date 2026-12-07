import pytest
from fastapi.testclient import TestClient
from api import app

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:     # runs the startup (model load)
        yield c

CODE = "def add(a, b):\n    return a + b\n\n\nprint(add(1, 2))\n"

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"

def test_analyse_returns_label_confidence_version(client):
    r = client.post("/analysis/code", json={"code": CODE})
    assert r.status_code == 200
    d = r.json()
    assert d["label"] in ("AI-generated", "Human-written")
    assert 0.5 <= d["confidence"] <= 1.0
    assert d["model_version"]

def test_decision_support_notice_present(client):
    assert "not proof" in client.post("/analysis/code", json={"code": CODE}).json()["notice"]

def test_ids_are_echoed(client):
    d = client.post("/analysis/code", json={"code": CODE, "student_id": "S01", "session_id": "X1"}).json()
    assert d["student_id"] == "S01" and d["session_id"] == "X1"

@pytest.mark.parametrize("payload", [{}, {"code": ""}, {"code": "   \n"}, {"code": 123}])
def test_bad_input_rejected(client, payload):
    assert client.post("/analysis/code", json=payload).status_code == 422