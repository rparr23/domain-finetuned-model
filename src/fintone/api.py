import os
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from fintone.inference import FinTonePredictor
from fintone.schema import Prediction

app = FastAPI(title="FinTone API", version="0.1.0")


class PredictRequest(BaseModel):
    text: str = Field(min_length=12, max_length=3000)


@lru_cache
def predictor() -> FinTonePredictor:
    return FinTonePredictor(os.environ["MODEL_PATH"], os.getenv("MODEL_VERSION", "local"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_version": os.getenv("MODEL_VERSION", "local")}


@app.post("/predict", response_model=Prediction)
def predict(request: PredictRequest) -> Prediction:
    return predictor().predict(request.text)
