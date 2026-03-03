from ydata_profiling import ProfileReport
import sys
import streamlit as st
from mlops_tp.config import df
# ------------- Affichage du rapprot ---------# 
import streamlit.components.v1 as components


# =========== APPLICATION ===================#
#     Pages de statistiques descriptives     #
# ===========================================#

def app_stats(df):
    """
    Fonction permettant d'afficcher les statistiques descriptives de la dataset
    """
    
    # ------- Eviter l'erreur Unicode ------ #
    sys.stdout.reconfigure(encoding="utf-8")

    st.set_page_config(page_title="Statistiques", layout="wide")
    
    # Analyse statistique avec Ydata
    profil = ProfileReport(df, title="Breast Cancer Dataset", explorative=True)
    profile_html = profil.to_html
    
    # --- Titre ---
    st.title("📊 Statistiques descriptives")
     
    # ----- Affichage du rapport ---#
    components.html(profile_html, height= 1000, scrolling = True)
    