import os
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent.parent / "mlops_tp"))
import streamlit as st
from config import df


# =========== APPLICATION ===================#
#     Pages de statistiques descriptives     #
# ===========================================#

def app_stats(df):
    # --- Pour éviter l'erreur Unicode sous Windows ---
    sys.stdout.reconfigure(encoding="utf-8")

    st.set_page_config(page_title="WADI Dashboard", layout="wide")

    # --- Titre ---
    st.title("📊 Statistiques descriptives du dataset WADI")

    # --- Chemin du CSV (relatif au script) ---
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # --- Affichage simple ---
    st.subheader("Aperçu des données (100 premières lignes)")
    st.dataframe(df.head(100))

    st.subheader("Dimensions du dataset")
    st.write(f"Lignes : {df.shape[0]}")
    st.write(f"Colonnes : {df.shape[1]}")

    # Statistiques
    if st.checkbox("Afficher statistiques descriptives"):
        st.dataframe(df.describe().T)  # stats numériques
        st.dataframe(df.isna().sum().to_frame(name="NAs"))
    