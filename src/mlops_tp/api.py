from src.mlops_tp.inference import predict, predict_proba
import json
from pathlib import Path
import time
from config import FEATURE_SCHEMA_PATH, MODEL_VERSION, TASK_TYPE

# ---------- POUR L'API FASTAPI -------------
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from inference import predict, predict_proba
from schemas import PredictRequest, PredictResponse, HealthResponse, MetadataResponse

# API pour le TP MLOps pour utiliserfr notre modèle depuis n'importe ou  

app = FastAPI(
    title="MLOps API",
    description="API REST pour modèle de classification (Logistic Regression)",
    version=MODEL_VERSION
)
# -------------------- GET /health -----------------
@app.get("/health", response_model=HealthResponse)
def health():
    """Vérifie que le service est opérationnel (est "vivant")"""
    return {"status": "ok"}


# -------------------- GET /metadata ---------------
@app.get("/metadata", response_model=MetadataResponse)
def metadata():
    """Retourne les métadonnées du modèle : features attendues, version, tâche."""

    if not FEATURE_SCHEMA_PATH.exists():
        # Erreur si le fichier de schema des features n'existe pas (surement parce que le modèle n'a pas été entraîné)
        raise HTTPException(
            status_code=503,
            detail="feature_schema.json introuvable. Lancez d'abord train.py."
        )

    with open(FEATURE_SCHEMA_PATH) as f:
        schema = json.load(f)

    return {
        "task": schema["task"],
        "features": schema["features"],
        "target": schema["target"],
        "model_version": MODEL_VERSION
    }


# ----------------- POST /predict -------------------
# Recoit les données et renvoie la prédiction. 
@app.post("/predict", response_model=PredictResponse)

def predict_endpoint(payload: PredictRequest):
    """
    Va recevoir un dictionnaire de features et retourne la prédiction.
    """
    start = time.time()

    try:
        prediction = predict(payload.features)
        probabilities = predict_proba(payload.features)
    except Exception as e:
        raise HTTPException(
            status_code=422,
            detail=f"Erreur lors de la prédiction : {str(e)}"
        )

    latency_ms = round((time.time() - start) * 1000, 2)

    return {
        "prediction": prediction,
        "task": TASK_TYPE,
        "probabilities": probabilities,
        "model_version": MODEL_VERSION,
        "latency_ms": latency_ms
    }
