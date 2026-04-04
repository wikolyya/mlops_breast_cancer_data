from pathlib import Path
from sklearn.datasets import load_breast_cancer

# ==================== CONFIG.PY =======================# 
# Configuration de toutes les constantes utilisées au cours du projet
# ======================================================#


# ----- Path de la dataset ---- #

df = (load_breast_cancer(as_frame=True))['frame']

# Schema
FEATURE_SCHEMA_PATH = Path("src/mlops_tp/artifacts/feature_schema.json")

# Paramètres du split 
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15
RANDOM_STATE = 42

# Métadonnées du modèle 
MODEL_VERSION = "1.0.0"
TASK_TYPE = "classification"
TARGET = "target"
LOGISTIC_REGRESSION = "LogisticRegression"
RANDOM_FOREST = "RandomForest"

# Mapping des classes : bénin ou malins
CLASS_MAPPING = {
    1: "malignant",
    0: "benign"
}

# Debug
BASE_DIR = Path(__file__).resolve().parent

# FIchiers artéfacts
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
SCHEMA_PATH = ARTIFACTS_DIR / "featture_schema.json"
RUN_INFO_PATH = ARTIFACTS_DIR / "run_info.json"