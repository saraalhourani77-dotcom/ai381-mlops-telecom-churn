from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/model.joblib")

app = FastAPI(
    title="Telecom Customer Churn Prediction Service",
    version="1.0.0",
    description="Production inference API for predicting telecom customer churn.",
)


class ChurnInput(BaseModel):
    tenure: int = Field(..., ge=0, le=120, description="Customer tenure in months")
    monthly_charges: float = Field(..., gt=0, description="Monthly bill amount")
    total_charges: float = Field(..., ge=0, description="Cumulative charges")
    contract_type: Literal["Month-to-month", "One year", "Two year"]
    tech_support: Literal["Yes", "No"]


class ChurnPrediction(BaseModel):
    churn_prediction: int
    churn_label: str
    churn_probability: float


def load_model(model_path: Path | None = None):
    target_path = MODEL_PATH if model_path is None else model_path
    if not target_path.exists():
        return None
    return joblib.load(target_path)


model = load_model()


@app.get("/health")
def health_check():
    current_model = model if model is not None else load_model()
    return {
        "status": "ok",
        "model_loaded": current_model is not None,
    }


@app.post("/predict", response_model=ChurnPrediction)
def predict_churn(payload: ChurnInput):
    active_model = model if model is not None else load_model()
    if active_model is None:
        raise HTTPException(status_code=503, detail="Model artifact not found. Run training first.")

    df = pd.DataFrame([payload.model_dump()])
    prob = float(active_model.predict_proba(df)[0][1])
    pred = int(prob >= 0.5)
    label = "Churn" if pred == 1 else "Stay"

    return ChurnPrediction(
        churn_prediction=pred,
        churn_label=label,
        churn_probability=round(prob, 4),
    )