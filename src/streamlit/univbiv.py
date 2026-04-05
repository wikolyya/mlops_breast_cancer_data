import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
import seaborn as sns
# -------- config ------ #
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "mlops_tp"))
from config import df


# =========== APPLICATION ===================#
#    Pages d'analyse univariée et bivariée   #
# ===========================================#
def app_univbiv(df):
    """
    Fonction peremttant de charger la page concernant l'analyse univariée et bivariée

    Args:
        df (dataframe): chargement de la dataset 
    """
    
    # ---------- UTF-8 ---- # 
    sys.stdout.reconfigure(encoding="utf-8")
    
    # ---------- Nom de la page ----- # 
    st.set_page_config(page_title="Analyse stats 1", layout="wide")
    
    # ---------- Title -------------- # 
    st.title("🔬 Analyse Univariée et Bivariée")
    
    
    # ------------------------------------------ ANALYSE UNIVARIEE --------------------------------------
    st.subheader("1. ANALYSE UNIVARIEE 🔗")
    
    # Récupération des colonnes numériques 
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    
    # --------- Selection des colonnes ------ # 
    select = st.multiselect(
        "Sélectionnez les colonnes que vous souhaitez analyser : ",
        options=num_cols,
        default=num_cols[:2] # Par défaut on sélectionne deux colonnes afin de montrer un aperçu
    )
    
    #------- Affichage des statistiques descriptives -- # 
    for sel in select:
        st.subheader(f"Statistiques de la colonne {sel}")
        st.write(df[sel].describe())
        st.write(f"Nombre de valeurs manquantes: {df[sel].isna().sum()}")
        
        
        # ---- Visualisation de la distribubtion
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.histplot(df[sel].dropna(), kde=True, ax=ax)
        ax.set_title(f"Distribution de la colonne {sel}")
        st.pyplot(fig)
        st.markdown("---")  # Séparateur entre les sections

    # ------------------------------------------- ANALYSE BIVARIEE ---------------------------------------
    st.subheader("2. ANALYSE BIVARIEE 🔗")
    st.subheader("Matrice de corrélation")
    
    corr_matrix = df[num_cols].corr(method="pearson")
    
    # Mise a plat de la matrice pour affichage
    cor_long = corr_matrix.stack().reset_index()
    cor_long.columns = ["Variable 1", "Variable 2", "Correlation"]
    
    
    #Filtre moitié supérieure et corrélationn forte
    cor_long = cor_long[cor_long["Variable 1"] < cor_long["Variable 2"]]
    cor_long = cor_long[cor_long["Correlation"].abs() > 0.95]
    cor_long = cor_long.reindex(
        cor_long["Correlation"].sort_values(ascending=False).index
    )
    
    #Affiche de la matrice de corrélation
    st.dataframe(cor_long)

    st.info("""
    **Interprétation :** Les features de taille (radius, perimeter, area) 
    sont fortement corrélées (>0.95). Cela peut créer de la redondance 
    dans le modèle.
    """)

    def get_corlong(cor_long):
        """
        Fonction qui retroune cor_long pour utilisation externe
        """

        return cor_long