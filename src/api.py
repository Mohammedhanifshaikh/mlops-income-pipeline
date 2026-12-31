import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.explain import build_facts, build_prompt
from src.llm import generate

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")
LOG_PATH = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup: load the model a single time, not per request
    state["model"] = joblib.load(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(title="Income Classifier API", version="1.1.0", lifespan=lifespan)


class Person(BaseModel):
    age: int = Field(..., ge=17, le=100)
    workclass: Optional[str] = None
    education: str
    education_num: int = Field(..., ge=1, le=16)
    marital_status: str
    occupation: Optional[str] = None
    relationship: str
    race: str
    sex: str
    capital_gain: int = Field(0, ge=0)
    capital_loss: int = Field(0, ge=0)
    hours_per_week: int = Field(..., ge=1, le=99)
    native_country: Optional[str] = None


class Prediction(BaseModel):
    prediction: int
    label: str
    probability_over_50k: float


class Explanation(Prediction):
    explanation: str
    backend: str
    latency_s: float
    prompt_tokens: int
    completion_tokens: int


def log_prediction(features: dict, result: Prediction) -> None:
    # Never let logging break a prediction
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": time.time(),
            **features,
            "prediction": result.prediction,
            "probability": result.probability_over_50k,
        }
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(record) + "\n")
    except OSError:
        pass


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=Prediction)
def predict(person: Person):
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # The pipeline expects NaN (not None) for missing values
    features = person.model_dump()
    row = {k: (np.nan if v is None else v) for k, v in features.items()}
    df = pd.DataFrame([row])

    proba = float(model.predict_proba(df)[0, 1])
    pred = int(proba >= 0.5)
    result = Prediction(
        prediction=pred,
        label=">50K" if pred else "<=50K",
        probability_over_50k=round(proba, 4),
    )
    log_prediction(features, result)
    return result


@app.post("/explain", response_model=Explanation)
def explain(person: Person):
    pred = predict(person)
    facts = build_facts(person.model_dump(), pred.prediction, pred.probability_over_50k)
    try:
        out = generate(build_prompt(facts), facts)
    except Exception:
        # Degrade gracefully: the LLM being down must not look like a model failure
        raise HTTPException(status_code=503, detail="LLM backend unavailable")
    return Explanation(
        **pred.model_dump(),
        explanation=out["text"],
        backend=out["backend"],
        latency_s=out["latency_s"],
        prompt_tokens=out["prompt_tokens"],
        completion_tokens=out["completion_tokens"],
    )
