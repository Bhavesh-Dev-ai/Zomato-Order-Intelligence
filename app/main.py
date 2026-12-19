from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0")

MODELS = Path("models")
eta_model = joblib.load(MODELS / "eta_xgb.joblib")
cancel_model = joblib.load(MODELS / "cancel_xgb.joblib")
triage_model = joblib.load(MODELS / "ticket_triage.joblib")
rag = joblib.load(MODELS / "rag_index.joblib")


class OrderFeatures(BaseModel):
    city: str = "Bengaluru"
    weather: str = "clear"
    distance_km: float
    prep_time_min: float
    rider_load: int = 1
    items: int = 2
    order_value_inr: float = 450.0
    promo_used: int = 0
    hour: int = 20
    is_weekend: int = 0
    is_peak_hour: int = 1


class TextQuery(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/eta")
def predict_eta(payload: OrderFeatures):
    df = pd.DataFrame([payload.model_dump()])
    eta = float(eta_model.predict(df)[0])
    return {"predicted_delivery_time_min": round(eta, 2)}


@app.post("/predict/cancel")
def predict_cancel(payload: OrderFeatures):
    df = pd.DataFrame([payload.model_dump()])
    prob = float(cancel_model.predict_proba(df)[0, 1])
    return {"cancellation_probability": round(prob, 4), "high_risk": prob >= 0.5}


@app.post("/support/triage")
def triage_ticket(payload: TextQuery):
    cat = triage_model.predict([payload.text])[0]
    return {"category": cat}


@app.post("/support/qa")
def policy_qa(payload: TextQuery):
    qv = rag["vectorizer"].transform([payload.text])
    sims = cosine_similarity(qv, rag["doc_mat"]).ravel()
    best_idx = int(np.argmax(sims))
    if sims[best_idx] < 0.18:
        return {"answer": "I do not have policy information to answer that question.", "source_id": "ABSTAIN", "score": float(sims[best_idx])}
    doc = rag["docs"][best_idx]
    return {"answer": doc["text"], "source_id": doc["id"], "score": round(float(sims[best_idx]), 4)}