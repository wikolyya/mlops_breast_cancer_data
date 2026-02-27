from fastapi import FastAPI
from src.mlops_tp.inference import predict, predict_proba
import json
from pathlib import Path
import time

# API pour le TP MLOps pour utiliserfr notre modèle depuis n'importe ou   

app = FastAPI(
    title="MLOps API",
    description="API REST pour modèle de classification",
    version="1.0.0"
)

# --------------- COnstantes ---------------

FEATURE_SCHEMA_PATH = Path("src/mlops_tp/artifacts/feature_schema.json")
MODELE_VERSION = "1.0.0"
# -------------------- GET /health -----------------
# Vérifie que le service fonctionne
@app.get("/health")
def health():
    return {"status": "ok"}

# -------------------- GET /metadata ---------------
# Explique comment utiliser le modèle
@app.get("/metadata")
def metadata():
    with open(FEATURE_SCHEMA_PATH) as f:
        schema = json.load(f)

    return {
        "task": schema["task"],
        "features": schema["features"],
        "target": schema["target"],
        "model_version": "1.0.0"
    }

# ----------------- POST /predict -------------------
# Recoit les données et renvoie la prédiction. 
@app.post("/predict")
def predict_endpoint(payload: dict):
    startime = time.time()
    input_data = payload["data"]

    prediction = predict(input_data)
    proba = predict_proba(input_data)
    
    latency_ms = round((time.time() - startime)* 1000, 2)

    return {
        "prediction": prediction,
        "probabilities": proba
    }