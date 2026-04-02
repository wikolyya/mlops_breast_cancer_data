import joblib
import pandas as pd
from pathlib import Path
from config import MODEL_PATH, CLASS_MAPPING
# Chargement ud modèle en une fois
model = joblib.load(MODEL_PATH)

# ----------- FONCTIONS -------------- #
def predict(input_data: dict):
    """
    Renvoie la classe prédite (label string) pour une observation.
    Args:
        input_data (dict): contient une observation
    """
    
    df = pd.DataFrame([input_data])
    pred = model.predict(df)[0]
    return CLASS_MAPPING[int(pred)]

def predict_proba(input_data: dict):
    """
    Renvoie des probas entre 0 et 1, si le modèle le supporte

    Args:
        input_data (dict): une observation
    """
    df = pd.DataFrame([input_data])

    pred_class = model.predict(df)[0]
    proba = model.predict_proba(df)[0]

    prediction_label = CLASS_MAPPING[pred_class]

    proba_dict = {
        CLASS_MAPPING[i]: float(p)
        for i, p in enumerate(proba)
    }

    return prediction_label, proba_dict
