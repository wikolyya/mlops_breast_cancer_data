from pathlib import Path
import sys

# Configuration du path pour pouvoir importer depuis src/mlops_tp
sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "mlops_tp"))

from inference import predict, predict_proba
from sklearn.datasets import load_breast_cancer
from config import CLASS_MAPPING

data = load_breast_cancer(as_frame=True)
SAMPLE = data["frame"].drop(columns=["target"]).iloc[0].to_dict() # Première ligne du datset
VALID_LABELS = set(CLASS_MAPPING.values())  # {"benign", "malignant"}


def test_returns_known_class():
    """predict() doit retourner un label connu."""
    prediction = predict(SAMPLE)
    # Vérifie que la prédiction est dans les labels connus
    assert prediction in VALID_LABELS


def test_proba_valid_range():
    """predict_proba() doit retourner des probas entre 0 et 1."""
    proba = predict_proba(SAMPLE)

    # Verifie que les probabilités sont dans la plage [0, 1] et existent
    assert proba is not None
    assert all(0.0 <= p <= 1.0 for p in proba.values())