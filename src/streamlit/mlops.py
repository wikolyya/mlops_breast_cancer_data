import streamlit as st
import json
import pandas as pd
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent / "mlops_tp"))
from config import df

artifacts_path = Path(__file__).parent.parent / "mlops_tp" / "artifacts"

with open(artifacts_path / "metrics.json") as f:
    metrics = json.load(f)

with open(artifacts_path / "feature_schema.json") as f:
    schema = json.load(f)

def mlops_app():
    """
    Affiche un rapport synthétique des résultats du projet MLOps.
    Ce rapport inclut :
    - Un résumé de la dataset utilisée (dimensions, features, target)   
    - Les performances du modèle (accuracy, f1_score, etc.)
    - Les corrélations fortes entre les features
    - Un timestamp de génération du rapport
    Le rapport est affiché au format JSON pour une lecture facile, et peut être téléchargé.
    """
    # --- Pour éviter l'erreur Unicode sous Windows ---

    sys.stdout.reconfigure(encoding="utf-8")    

    # ==================== TITRE ====================
    st.set_page_config(page_title="Résumé MLOps", layout="wide")
    st.title("📊 Résumé MLOps - Breast Cancer Wisconsin")

    st.divider()

    # ==================== CORRÉLATIONS ====================
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    corr_matrix = df[num_cols].corr(method="pearson")
    cor_long = corr_matrix.stack().reset_index()
    cor_long.columns = ["Variable 1", "Variable 2", "Corrélation"]
    cor_long = cor_long[cor_long["Variable 1"] < cor_long["Variable 2"]]
    cor_long = cor_long[cor_long["Corrélation"].abs() > 0.95]
    cor_long = cor_long.sort_values("Corrélation", ascending=False)

    # ==================== RAPPORT JSON ====================
    st.subheader("📊 Résumé MLOps")

    summary = {
        # Rapport sur la dataset 
        "dataset": {
            "name": "Breast Cancer Wisconsin",
            "shape": list(df.shape),
            "features": len(schema["features"]),
            "target": schema["target"],
            "task": schema["task"]
        },

        # Rapport sur le modèle
        "model": {
            "version": metrics["model_version"],
            "accuracy": metrics["accuracy"],
            "f1_score": metrics["f1_score"],
            "roc_auc": metrics.get("roc_auc", "N/A"),
            "trained_at": metrics["timestamp"]
        },


        # Rapport sur les corrélations fortes
        "correlations_fortes": [
            {
                "variable_1": row["Variable 1"],
                "variable_2": row["Variable 2"],
                "correlation": round(row["Corrélation"], 4)
            }
            for _, row in cor_long.iterrows()
        ],

        # Heure où a été généré le rapport
        "generated_at": datetime.now().isoformat()
    }

    # ==================== AFFICHAGE ====================
    st.json(summary)


    # Si souhaité, possibilité de télécharger le rapport au format JSON
    st.download_button(
        "📥 Télécharger le rapport JSON",
        data=json.dumps(summary, indent=4),
        file_name="rapport_mlops.json"
    )