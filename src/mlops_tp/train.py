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

# -- Librairies liées aux métriques  -- #
from sklearn.metrics import accuracy_score, f1_score 
from datetime import datetime, timezone

# ---- COnfiguration ---- #
from config import (
    RANDOM_STATE, TRAIN_SIZE, VAL_SIZE, TEST_SIZE,
    TARGET, ARTIFACTS_DIR, TASK_TYPE, MODEL_VERSION,
    CLASS_MAPPING, df
)

# ---- MLFLOW ------- # 
import mlflow
import mlflow.sklearn

import joblib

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
        """_summary_

        Returns:
            X,y test et train : Retourne les ensembles de données séparés
        """
        
        X = self.df.drop(columns=[self.config["TARGET"]])
        y = self.df[self.config["TARGET"]]

        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y,
            test_size=1 - self.config["TRAIN_SIZE"],
            stratify=y,
            random_state=self.config["RANDOM_STATE"]
        )

        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=0.5,
            stratify=y_temp,
            random_state=self.config["RANDOM_STATE"]
        )

        return X_train, X_val, X_test, y_train, y_val, y_test

    # ================= CONSTRUCTION DE LA PIPELINE ================ # 
    def build_pipeline(self, X_train):
        num_features = X_train.select_dtypes(include="number").columns.tolist()

        preprocessor = ColumnTransformer([
            ("num", StandardScaler(), num_features)
        ])

        model_type = self.config.get("model_type", "LogisticRegression")
        if model_type == "RandomForest":
            clf = RandomForestClassifier(
                n_estimators=self.config.get("n_estimators", 100),
                random_state=self.config["RANDOM_STATE"]
            )
        else:
            clf = LogisticRegression(
                C=self.config.get("C", 1.0),
                random_state=self.config["RANDOM_STATE"]
            )

        self.model = Pipeline([
            ("preprocessing", preprocessor),
            ("clf", clf)    # Type de modèle 
        ])

    def train(self, X_train, y_train):
        """E ntraîne la pipeline sur les données d'entraînement."""
        self.model.fit(X_train, y_train)

    # ================== ÉVALUATION DU MODELE =============== #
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
        Lance un entraînement avec suivi MLFlow.
        Enregistre les artefacts et les métriques.
        """


        mlflow.set_experiment("mlops_tp_breast_cancer")

        with mlflow.start_run():
            # Paramètres     ---- 
            mlflow.log_param("model_type", self.config.get("model_type", "LogisticRegression"))
            mlflow.log_param("random_state", self.config["RANDOM_STATE"])
            mlflow.log_param("train_size", self.config["TRAIN_SIZE"])



            # TODO: Penser à vérifier si 'C' doit être optimisé par GridSearch pour ce dataset spécifique
            # Note: La valeur par défaut de 1.0 fonctionne bien ici, mais on pourrait tester 0.1 si on a du overfitting.
            mlflow.log_param("C", self.config.get("C", 1.0))              
            mlflow.log_param("max_iter", self.config.get("max_iter", 1000))  # Nombre maximum d'itérations pour la convergence

            # Entraînement    ----
            X_train, X_val, X_test, y_train, y_val, y_test = self.split_data()
            self.build_pipeline(X_train)
            self.train(X_train, y_train)

            # Métriques       ----
            metrics = self.evaluate(X_val, y_val)
            mlflow.log_metric("accuracy", metrics["accuracy"])
            mlflow.log_metric("f1_score", metrics["f1_score"])


            # Modèle dans MLflow     ----
            mlflow.sklearn.log_model(self.model, "model")

            # Artefact      ----
            X = self.df.drop(columns=[self.config["TARGET"]])
            self.save_artifacts(metrics, X)




            mlflow.log_artifact(str(self.config["ARTIFACTS_DIR"] / "metrics.json"))
            mlflow.log_artifact(str(self.config["ARTIFACTS_DIR"] / "feature_schema.json"))
            mlflow.log_artifact(str(self.config["ARTIFACTS_DIR"] / "run_info.json"))
        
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
        "MODEL_VERSION": MODEL_VERSION
    }

    trainer = Trainer(df, config)
    metrics = trainer.run()
    print("Métriques d'évaluation :", metrics)
