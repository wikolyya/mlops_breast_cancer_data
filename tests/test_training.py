"""
test_training.py — Tests de l'entraînement
"""

import pytest
import sys
from pathlib import Path

# Permet d'importer depuis src/mlops_tp
sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "mlops_tp"))

from train import Trainer
from config import (
    df, TARGET, ARTIFACTS_DIR, TASK_TYPE, MODEL_VERSION,
    TRAIN_SIZE, VAL_SIZE, TEST_SIZE, RANDOM_STATE
)

CONFIG = {
    "TARGET": TARGET,
    "ARTIFACTS_DIR": ARTIFACTS_DIR,
    "TASK_TYPE": TASK_TYPE,
    "MODEL_VERSION": MODEL_VERSION,
    "TRAIN_SIZE": TRAIN_SIZE,
    "VAL_SIZE": VAL_SIZE,
    "TEST_SIZE": TEST_SIZE,
    "RANDOM_STATE": RANDOM_STATE,
    "model_type": "LogisticRegression",
    "C": 1.0,
    "max_iter": 1000,
}


def test_split_shapes():
    """Vérifie que le split produit les bonnes proportions."""
    trainer = Trainer(df, CONFIG)

    # ON active la fonction
    X_train, X_val, X_test, y_train, y_val, y_test = trainer.split_data()

    # On vérifie que la somme des ensmeble est égale à la taille du dataset
    total = len(X_train) + len(X_val) + len(X_test)
    assert total == len(df)

    # CORRECTION DE L'ERREUR : On s'assure que la taille du train est plus grande que celle de val 
    assert len(X_train) > len(X_val)

    # TEST CI : On provoque une erreur ici
    # assert len(X_train) == len(X_val)

    # Avec des tailles impaires, il peut y avoir une différence de 1 entre val et test, mais pas plus
    assert abs(len(X_val) - len(X_test)) <= 1


def test_run_produces_artifacts():
    """Vérifie que l'entraînement génère bien les artefacts attendus."""
    trainer = Trainer(df, CONFIG)
    metrics = trainer.run()

    # Vérifie que les artefacts attendus sont bien créés
    assert (ARTIFACTS_DIR / "model.joblib").exists(), "model.joblib manquant"
    assert (ARTIFACTS_DIR / "metrics.json").exists(), "metrics.json manquant"
    assert (ARTIFACTS_DIR / "feature_schema.json").exists(), "feature_schema.json manquant"
    assert (ARTIFACTS_DIR / "run_info.json").exists(), "run_info.json manquant"


def test_metrics_values():
    """Vérifie que les métriques sont dans des plages réalistes."""
    trainer = Trainer(df, CONFIG)
    metrics = trainer.run()

    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1_score"] <= 1.0
    # Pour breast_cancer avec LR, on s'attend à > 90%
    assert metrics["accuracy"] > 0.90, f"Accuracy trop faible : {metrics['accuracy']}"
