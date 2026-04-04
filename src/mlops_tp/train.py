# ======================= #
# Entrainement du modèle avec suivi MLflow
# ======================= #

# -- Importation des librairies -- #

import pandas as pd
import numpy as np
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import  train_test_split
from pathlib import Path
#ydata_profiling non utilisé car déprécié

# -- Librairies liées aux pipelines -- #

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Préprocessing
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# -- Librairies liées aux métriques  -- #
from sklearn.metrics import accuracy_score, f1_score 
from datetime import datetime, timezone

# ---- COnfiguration ---- #
from config import (
    RANDOM_STATE, TRAIN_SIZE, VAL_SIZE, TEST_SIZE,
    TARGET, ARTIFACTS_DIR, TASK_TYPE, MODEL_VERSION,
    CLASS_MAPPING, LOGISTIC_REGRESSION, RANDOM_FOREST, df
)

# ---- MLFLOW ------- # 
import mlflow
import mlflow.sklearn

import joblib



# ----- TEST ----- #
import sys
print("Python version:", sys.version)
print(sys.executable)

class Trainer:
    """
    Pour le déploiement du modèle,  on créé une classe afin de faciliter les appels 
    """
    def __init__(self, df: pd.DataFrame, config: dict):
        
        """ 
        Approche orientée objet 
        params : df : DataFrame contenant les features et la target
                 config : Dictionnaire de configuration (hyperparamètres, chemins, etc.)
        """
        self.df = df
        self.config = config
        self.model = None

        # créer dossier artifacts
        self.config["ARTIFACTS_DIR"].mkdir(parents=True, exist_ok=True)

    #  ============ Séparation en ensemble de train/test/validation ==========  # 
    def split_data(self):
        """
        Séparer les données en train / validation / test
        avec gestion simple des valeurs manquantes

        return : X_train, X_val, X_test, y_train, y_val, y_test les ensembles de données séparés
        """
        df = self.df.copy()

        # Remplacer les valeurs manquantes numériques par la moyenne
        num_cols = df.select_dtypes(include="number").columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

        # Remplacer les valeurs manquantes catégorielles par le mode
        cat_cols = df.select_dtypes(include="object").columns
        for c in cat_cols:
            df[c] = df[c].fillna(df[c].mode()[0])

        # Séparation des données en features et target
        X = df.drop(columns=[self.config["TARGET"]])
        y = df[self.config["TARGET"]]

        # Séparation en ensembles d'entraînement, de validation et de test
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y,
            test_size=1 - self.config["TRAIN_SIZE"],
            stratify=y,
            random_state=self.config["RANDOM_STATE"]
        )

        # Séparation de l'ensemble de validation et de test
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=0.5,
            stratify=y_temp,
            random_state=self.config["RANDOM_STATE"]
        )

        return X_train, X_val, X_test, y_train, y_val, y_test

    # ================= CONSTRUCTION DE LA PIPELINE ================ # 
    @mlflow.trace
    def build_pipeline(self, X_train):
        """
        Construire la pipeline de prétraitement et le modèle.
        """
        # Identifier les colonnes numériques et catégorielles
        num_features = X_train.select_dtypes(include="number").columns.tolist()
        cat_features = X_train.select_dtypes(include="object").columns.tolist()

        preprocessor = ColumnTransformer([
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
        ])

        # Choix du modèle
        model_type = self.config.get("model_type", "LogisticRegression")
        if model_type == "RandomForest":
            clf = RandomForestClassifier(
                n_estimators=self.config.get("n_estimators", 100),
                random_state=self.config["RANDOM_STATE"]
            )
        else:
            clf = LogisticRegression(
                C=self.config.get("C", 1.0),
                max_iter=self.config.get("max_iter", 1000),
                random_state=self.config["RANDOM_STATE"]
            )

        # Pipeline finale
        self.model = Pipeline([
            ("preprocessing", preprocessor),
            ("clf", clf)
        ])

    @mlflow.trace
    def train(self, X_train, y_train):
        """E ntraîne la pipeline sur les données d'entraînement."""
        self.model.fit(X_train, y_train)

    # ================== ÉVALUATION DU MODELE =============== #
    @mlflow.trace
    def evaluate(self, X_val: pd.DataFrame, y_val: pd.Series) -> dict:
        y_pred = self.model.predict(X_val)

        # Metriques d'évaluation avec arrondi pour plus de lisibilité
        metrics = {
            "accuracy": round(float(accuracy_score(y_val, y_pred)), 4),
            "f1_score": round(float(f1_score(y_val, y_pred, average="weighted")), 4),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": self.config.get("MODEL_VERSION", "1.0.0")
        }

        return metrics

    # ============= SAUVERGARDE DES ARTIFACTS ============ #
    def save_artifacts(self, metrics: dict, X: pd.DataFrame):

        """Sauvegarde les artefacts : modèle, métriques, schema des features, run_info."""
        path = self.config["ARTIFACTS_DIR"]
        
        # Modèle ----
        joblib.dump(self.model, path / "model.joblib")

        # Metriques ----

        with open(path / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)

        # Schema des features ----
        feature_schema = {
            "features": list(X.columns),
            "target": self.config["TARGET"],
            "task": self.config["TASK_TYPE"]
        }

        with open(path / "feature_schema.json", "w") as f:
            json.dump(feature_schema, f, indent=4)
            


        # Run_info -----
        run_info = {
            "dataset": {
                "name": "load_breast_cancer",
                "source": "sklearn.datasets.load_breast_cancer"
            },
            "shape": list(self.df.shape),
            "target": self.config["TARGET"],
            "split": {
                "train": self.config["TRAIN_SIZE"],
                "validation": self.config["VAL_SIZE"],
                "test": self.config["TEST_SIZE"]
            },
            "random_state": self.config["RANDOM_STATE"]
        }

        with open(path / "run_info.json", "w") as f:
            json.dump(run_info, f, indent=4)


    # ======================== RUN ========================== #
    def run(self):
        """
        Lance un entraînement avec suivi MLflow.
        Enregistre les artefacts et les métriques.
        """

        from datetime import datetime

        # -----------------------------
        # Créer un nom unique pour le run
        # -----------------------------
        run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        mlflow.set_experiment("mlops_tp_breast_cancer")

        # Créer un dossier artifacts unique pour ce run
        ARTIFACTS_DIR = self.config["ARTIFACTS_DIR"] / run_name
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

        with mlflow.start_run(run_name=run_name):
            # -----------------------------
            # Logger tous les paramètres
            # -----------------------------
            mlflow.log_param("model_type", self.config.get("model_type", "LogisticRegression"))
            mlflow.log_param("random_state", self.config["RANDOM_STATE"])
            mlflow.log_param("train_size", self.config["TRAIN_SIZE"])
            mlflow.log_param("C", self.config.get("C", 1.0))
            mlflow.log_param("n_estimators", self.config.get("n_estimators", 100))
            mlflow.log_param("max_iter", self.config.get("max_iter", 1000))

            # -----------------------------
            # Split des données
            # -----------------------------
            X_train, X_val, X_test, y_train, y_val, y_test = self.split_data()

            # -----------------------------
            # Construction et entraînement du modèle
            # -----------------------------
            self.build_pipeline(X_train)
            self.train(X_train, y_train)

            # -----------------------------
            # Évaluation
            # -----------------------------
            metrics = self.evaluate(X_val, y_val)
            mlflow.log_metric("accuracy", metrics["accuracy"])
            mlflow.log_metric("f1_score", metrics["f1_score"])

            # -----------------------------
            # Sauvegarde du modèle et artefacts
            # -----------------------------
            joblib.dump(self.model, ARTIFACTS_DIR / "model.joblib")

            with open(ARTIFACTS_DIR / "metrics.json", "w") as f:
                json.dump(metrics, f, indent=4)

            X = self.df.drop(columns=[self.config["TARGET"]])
            feature_schema = {
                "features": list(X.columns),
                "target": self.config["TARGET"],
                "task": self.config["TASK_TYPE"]
            }
            with open(ARTIFACTS_DIR / "feature_schema.json", "w") as f:
                json.dump(feature_schema, f, indent=4)

            run_info = {
                "dataset": {
                    "name": "load_breast_cancer",
                    "source": "sklearn.datasets.load_breast_cancer"
                },
                "shape": list(self.df.shape),
                "target": self.config["TARGET"],
                "split": {
                    "train": self.config["TRAIN_SIZE"],
                    "validation": self.config["VAL_SIZE"],
                    "test": self.config["TEST_SIZE"]
                },
                "random_state": self.config["RANDOM_STATE"]
            }
            with open(ARTIFACTS_DIR / "run_info.json", "w") as f:
                json.dump(run_info, f, indent=4)

            # -----------------------------
            # Log artefacts dans MLflow
            # -----------------------------
            mlflow.log_artifact(str(ARTIFACTS_DIR / "metrics.json"))
            mlflow.log_artifact(str(ARTIFACTS_DIR / "feature_schema.json"))
            mlflow.log_artifact(str(ARTIFACTS_DIR / "run_info.json"))
            mlflow.sklearn.log_model(self.model, "model")

        return metrics
    

    # ======================== MAIN ========================== #
if __name__ == "__main__":
    config = {
        "RANDOM_STATE": RANDOM_STATE,
        "TRAIN_SIZE": TRAIN_SIZE,
        "VAL_SIZE": VAL_SIZE,
        "TEST_SIZE": TEST_SIZE,
        "TARGET": TARGET,
        "ARTIFACTS_DIR": ARTIFACTS_DIR,
        "TASK_TYPE": TASK_TYPE,
        "MODEL_VERSION": MODEL_VERSION,
        "CLASS_MAPPING": CLASS_MAPPING,

        "model_type": LOGISTIC_REGRESSION,
        "C": 0.1
    }

    trainer = Trainer(df, config)
    metrics = trainer.run()
    print("Métriques d'évaluation :", metrics)
