
from pathlib import Path
import json

import numpy as np
import xgboost as xgb

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "xgboost_final_model.json"
CONFIG_PATH = ARTIFACT_DIR / "model_threshold_config.json"

with open(CONFIG_PATH, "r") as f:
    CONFIG = json.load(f)

THRESHOLD = float(CONFIG["selected_threshold"])
FEATURES = CONFIG["features"]

model = xgb.XGBClassifier()
model.load_model(str(MODEL_PATH))

app = FastAPI(
    title="Crypto Illicit Transaction Detection API",
    description="XGBoost-based Bitcoin transaction classification API",
    version="1.0.0"
)


class TransactionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: dict[str, float]


class PredictionResponse(BaseModel):
    prediction: int
    classification: str
    illicit_probability: float
    licit_probability: float
    threshold: float


@app.get("/")
def root():
    return {
        "message": "Crypto Illicit Transaction Detection API",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model": "XGBoost",
        "threshold": THRESHOLD,
        "feature_count": len(FEATURES)
    }


@app.get("/model-info")
def model_info():
    return {
        "algorithm": "XGBoost",
        "feature_count": len(FEATURES),
        "threshold": THRESHOLD,
        "threshold_strategy": CONFIG["threshold_strategy"],
        "features": FEATURES
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: TransactionInput):

    supplied = request.features

    missing = [name for name in FEATURES if name not in supplied]
    extra = [name for name in supplied if name not in FEATURES]

    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={
                "missing_features": missing,
                "unexpected_features": extra
            }
        )

    try:
        values = [float(supplied[name]) for name in FEATURES]
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=422,
            detail="All feature values must be numeric."
        )

    if not np.isfinite(values).all():
        raise HTTPException(
            status_code=422,
            detail="Feature values must be finite numbers."
        )

    X = np.asarray([values], dtype=np.float32)

    probability = float(model.predict_proba(X)[0, 1])
    prediction = int(probability >= THRESHOLD)

    return PredictionResponse(
        prediction=prediction,
        classification="Illicit" if prediction == 1 else "Licit",
        illicit_probability=probability,
        licit_probability=1.0 - probability,
        threshold=THRESHOLD
    )
