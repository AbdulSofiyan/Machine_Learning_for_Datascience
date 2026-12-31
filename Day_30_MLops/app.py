from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model import predict_cancer

app = FastAPI(
    title="Day 30 - ML Prediction API",
    description=(
        "Educational API demonstrating how to serve a trained "
        "scikit-learn model. It is not a medical diagnostic service."
    ),
    version="1.0.0",
)

class PredictionInput(BaseModel):
    features: list[float] = Field(
        ...,
        min_length=30,
        max_length=30,
        description="Exactly 30 numeric features in the dataset's feature order.",
        examples=[[
            17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471,
            0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399,
            0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33,
            184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189
        ]],
    )

@app.get("/")
def home():
    return {
        "message": "ML Prediction API is running",
        "docs": "/docs",
        "endpoint": "POST /predict",
    }

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}

@app.post("/predict")
def predict(data: PredictionInput):
    try:
        return predict_cancer(data.features)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
