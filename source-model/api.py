import explain
"""api.py: CodeTrace AI analysis API (prototype)."""
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import predictor

NOTICE = ("Decision support only. This score is not proof of misconduct; "
          "an instructor must review the evidence before any action.")   # FR-44

@asynccontextmanager
async def lifespan(app):
    predictor._load()          # load the model once at startup, not per request
    yield

app = FastAPI(title="CodeTrace AI: Analysis API", version="0.1", lifespan=lifespan)

class CodeIn(BaseModel):
    code: str = Field(..., min_length=1, max_length=200_000)
    student_id: str | None = None
    session_id: str | None = None

@app.get("/health")
def health():
    return {"status": "ok", "model_version": predictor.MODEL_VERSION, "device": predictor.DEVICE}

@app.post("/analysis/code")
def analyse_code(body: CodeIn):
    if not body.code.strip():
        raise HTTPException(status_code=422, detail="code must not be empty")
    result = predictor.predict_code(body.code)   # <- dedented
    try:
        explanation = explain.explain_code(body.code)
    except Exception as e:
        explanation = {"error": f"explanation unavailable: {e}"}
    return {**result, "explanation": explanation, "student_id": body.student_id,
            "session_id": body.session_id, "notice": NOTICE}