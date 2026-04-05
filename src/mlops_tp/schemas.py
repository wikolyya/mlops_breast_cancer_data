from pydantic import BaseModel, field_validator
from typing import Dict, Any


class PredictRequest(BaseModel):
    """
    Structure attendue pour POST /predict.
    Exemple :
        {
            "features": {
                "mean radius": 14.0,
                "mean texture": 20.1,
                ...
            }
        }
    """
    features: Dict[str, Any]

    @field_validator("features")
    @classmethod
    def features_not_empty(cls, v):
        # Validation pour s'assurer que le dictionnaire de features n'est pas vide
        if not v:
            raise ValueError("Le dictionnaire 'features' ne peut pas être vide.")
        return v


class PredictResponse(BaseModel):
    """Réponse standardisée de POST /predict."""


    prediction: str                     # malignant ou benign
    task: str                           # classification    
    probabilities: Dict[str, float]     # {"malignant": 0.8, "benign": 0.2} par exemple
    model_version: str                  # version du modèle utilisé pour la prédiction
    latency_ms: float                   # temps de prédiction en millisecondes


class HealthResponse(BaseModel):
    """"Réponse de GET /health."""
    status: str               # "ok" si opérationnel 
    version: str = None      # doit afficher "test CD" + est optionnel avec None


class MetadataResponse(BaseModel):
    task: str               # type de tâche (classification, regression, etc.)
    features: list          # liste des features attendues par le modèle
    target: str         # nom de la variable cible
    model_version: str      # version du modèle
