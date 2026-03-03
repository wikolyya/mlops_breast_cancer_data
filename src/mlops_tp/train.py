# -- Importation des librairies -- #

import pandas as pd
import numpy as np
import json
from sklearn.model_selection import  train_test_split
from sklearn.datasets import load_breast_cancer
from pathlib import Path
from ydata_profiling import ProfileReport 

# -- Librairies liées aux pipelines -- #

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# -- Librairies liées aux métriques  -- #
from sklearn.metrics import accuracy_score, f1_score 
from datetime import datetime, timezone

# ----- Front end ------- #
import streamlit as st 

# ---- COnfiguration ---- #
from config import RANDOM_STATE, TRAIN_SIZE, VAL_SIZE, TEST_SIZE, TARGET, ARTIFACTS_DIR, TASK_TYPE

import joblib

#  ============ Séparation en ensemble de train/test/validation ==========  # 

def train_data():
    """
    Fonction streamlit permettant l'affichage du rendu d'apprentissage
    """

    df = (load_breast_cancer(as_frame=True))['frame']

    # Analyse statistique avec Ydata
    profil = ProfileReport(df, title="Breast Cancer Dataset", explorative=True)
    

    # Séparation des données en X et y 
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Première séparation entre ensemble de train et les autres 70% / 30 %
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3,
        stratify=y,
        random_state=RANDOM_STATE
    )

    # Deuxième séparation pour validation et test 15% / 15%
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5,
        stratify=y_temp,
        random_state=RANDOM_STATE
    )
    
    def file_exists(file_name):
        """
        Permet de vérifier si un fichier exists
        """
        path = ARTIFACTS_DIR / file_name
        file_exists = path.exists()
        
        if file_exists:
            st.success(f"Fichier {file_name} crée avec succès.")
        else:
            st.error(f"Erreur: Fichier {file_name} non créée")

    # ------- run_info.json ------ #
    run_info = {
        "dataset": {
            "name": "load_breast_cancer",
            "source": "https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data"
        },
        "shape": list(df.shape),
        "target": TARGET,
        "split": {"train" : TRAIN_SIZE,"validation" : VAL_SIZE,"test" : TEST_SIZE},
        "random_state" : RANDOM_STATE  
    }

    with open(ARTIFACTS_DIR / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=4)
        
    file_exists("run_info.json")   

    # =================== Pipeline ==================== #

    # On sélectionne les colonnes numériques 
    num_features = X_train.select_dtypes(include="number").columns.tolist()

    # On crée la pipeline
    preprocessor = ColumnTransformer(
        [("num", StandardScaler(), num_features)]
    )

    pipe = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("clf", LogisticRegression())
    ])

    pipe.fit(X_train, y_train)
    y_pred_val = pipe.predict(X_val)


    # ----- metrics.json --- #
    metrics = {
        "accuracy" : accuracy_score(y_val, y_pred_val),
        "f1_score" : f1_score(y_val, y_pred_val, average = "weighted"),
        "timestamp" : datetime.now(timezone.utc).isoformat(),
        "hyperparameters" : {"model":"LogisticRegression"}
    }

    with open(ARTIFACTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    joblib.dump(pipe, ARTIFACTS_DIR / "model.joblib")


    # ---- feature_schema.json ------ #

    feature_schema = {
        "features" : list(X.columns),
        "target" : TARGET,
        "task": TASK_TYPE
    }

    with open(ARTIFACTS_DIR / "feature_schema", "w") as f:
        json.dump(feature_schema, f, indent=4)
        
    joblib.dump(pipe, ARTIFACTS_DIR / "features_schema.joblib")