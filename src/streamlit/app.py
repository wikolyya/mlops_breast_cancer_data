import streamlit as st
import mlops_tp
from mlops_tp.config import df
from stats import app_stats
from univbiv import app_univbiv

st.set_page_config(page_title="Projet MLOps")

st.sidebar("Naviguation")
page = st.sidebar("Aller à :", ["Accueil", "Stats", "Univariée/Bivariée", "Modèle"])

if page == "Accueil":
    st.title("Bienvenue sur le Dashboard du projet MLOps")
    st.subheader("Victoria Bouchet - M1 IA")
    st.write("""
              Pour la réalisation de ce projet, j'ai choisi de travailler avec la dataset 
              Breast Cancer Wisconsin Diagnostic, une dataset datant de 1995. POssédant 3à features et 569 instances,
              elle sera utilisée afin de développer et déployer un modèle de ML grâce aux techniques de MLOps. 
              
              
              Vous pouvez utiliser la barre de naviguation latérale afin de changer de pages.
              
              - **Stats** : statistiques descriptives de la dataset
              - **Univariée/Bivariée** : Visualisation interactive
              """)
    
elif page == "Stats":
    app_stats(df)
    
elif page == "Univariée/Bivariée":
    app_univbiv(df)
    
elif page == "Modèle":
    st.title("Performance et éxecution du modèle de ML")
    st.write("Contenu à venir...")
