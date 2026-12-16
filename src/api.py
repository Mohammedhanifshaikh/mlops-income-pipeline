import os
from contextlib import asynccontextmanager
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup: load the model a single time, not per request
    state["model"] = joblib.load(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(title="Income Classifier API", version="1.0.0", lifespan=lifespan)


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


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=Prediction)
def predict(person: Person):
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # The pipeline expects NaN (not None) for missing values
    row = {k: (np.nan if v is None else v) for k, v in person.model_dump().items()}
    df = pd.DataFrame([row])

    proba = float(model.predict_proba(df)[0, 1])
    pred = int(proba >= 0.5)
    return Prediction(
        prediction=pred,
        label=">50K" if pred else "<=50K",
        probability_over_50k=round(proba, 4),
    )
