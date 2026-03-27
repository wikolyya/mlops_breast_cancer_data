# -- Importation des librairies -- #

import pandas as pd
import numpy as np
import json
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
from config import RANDOM_STATE, TRAIN_SIZE, VAL_SIZE, TEST_SIZE, TARGET, ARTIFACTS_DIR, TASK_TYPE, df


# ---- MLFLOW ------- # 


import joblib

class Trainer:
    """
    Pour le déploiement du modèle,  on créé une classe afin de faciliter les appels 
    """
    def __init__(self, df, config):
        
        """ 
        Approche orientée objet 
        params : df : Base de donnée utilisée
        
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
            test_size=0.3,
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

        self.model = Pipeline([
            ("preprocessing", preprocessor),
            ("clf", LogisticRegression())    # Type de modèle 
        ])

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def evaluate(self, X_val, y_val):
        y_pred = self.model.predict(X_val)

        metrics = {
            "accuracy": accuracy_score(y_val, y_pred),
            "f1_score": f1_score(y_val, y_pred, average="weighted"),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

        return metrics

    # ============= SAUVERGARDE DES ARTIFACTS ============ #
    def save_artifacts(self, metrics, X):
        path = self.config["ARTIFACTS_DIR"]
        
        # Metriques ----

        with open(path / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)

        joblib.dump(self.model, path / "model.joblib")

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
                "source": "https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data"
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
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data()

        self.build_pipeline(X_train)
        self.train(X_train, y_train)

        metrics = self.evaluate(X_val, y_val)

        X = self.df.drop(columns=[self.config["TARGET"]])
        self.save_artifacts(metrics, X)

        return metrics