import pytest
import sys
from pathlib import Path
from fastapi.testclient import TestClient # cet import permet de tester les endpoints de l'API FastAPI

sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "mlops_tp"))

from api import app
from sklearn.datasets import load_breast_cancer

client = TestClient(app)  # Crée un client de test pour l'API FastAPI : permet d'envoyer des requêtes à l'API sans la faire tourner sur un serveur réel

# Exemple de features valides
_raw = load_breast_cancer(as_frame=True)
VALID_FEATURES = _raw["frame"].drop(columns=["target"]).iloc[0].to_dict()


# ==================== /health ====================
def test_health_status_200():
    response = client.get("/health")
    assert response.status_code == 200  #code de status 200 signifie que la requete a reussi


def test_health_returns_ok():
    # Verifie que le endpoint /health retourne un status "ok"
    response = client.get("/health")
    assert response.json()["status"] == "ok"


# ==================== /metadata ====================
def test_metadata_status_200():
    response = client.get("/metadata")
    assert response.status_code == 200 # Le status code 200 signifie que la requete a reussi


def test_metadata_has_expected_keys():
    # Verifie que le endpoint /metadata retourne les clés attendues
    response = client.get("/metadata")
    data = response.json()
    assert "task" in data
    assert "features" in data
    assert "target" in data
    assert "model_version" in data


# ==================== /predict ====================
def test_predict_valid_input_200():
    response = client.post("/predict", json={"features": VALID_FEATURES})
    assert response.status_code == 200


def test_predict_response_structure():
    # Verifie que la réponse du endpoint /predict contient les clés attendues
    response = client.post("/predict", json={"features": VALID_FEATURES})
    data = response.json()

    # Vérifie que les clés attendues sont présentes dans la réponse
    assert "prediction" in data
    assert "task" in data
    assert "probabilities" in data
    assert "model_version" in data
    assert "latency_ms" in data