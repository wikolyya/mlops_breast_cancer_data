import mlflow
import pandas as pd
import numpy as np
import train, inference, config, api


def main():
    mlflow.set_experiment("mon_projet_ml")

    with mlflow.start_run():

        # ---- Paramètres ----- #
        mlflow.log_params("model_type", "LogisticRegression")
        mlflow.log_params("random_state", RANDOM_STATE)

        X_train, X_val, X_test, y_train, y_val, y_test = split_data()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # ----- Metriques ---- # 
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1_score)

        # ----- Modèle ----- #
        mlflow.sklearn.log_model(model, "model")

if "__name__" == "__main__":
        main()