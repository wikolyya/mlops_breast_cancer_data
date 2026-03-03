# Fichier test_training : but savoir si le modèle a été crée

from pathlib import Path
import subprocess
import streamlit as st


def test_create_model():
    """
    Fonction qui teste si le modele généré dans train.py se créée
    """
    
    subprocess.run(
        ["python", "src/mlops_tp/train.py"],
        check=True
    )
    
    model_path = Path("src/mlops_tp/artifacts/model.joblib")
    assert model_path.exists()    