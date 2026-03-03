from src.mlops_tp.inference import predict, predict_proba
from sklearn.datasets import load_breast_cancer
import streamlit as st

def returns_known_class():
    """
    Fonction vérifiant si predict de inference.py
    renvoie une classe connue 
    """
    data = load_breast_cancer(as_frame=True)
    X = data.data

    sample = X.iloc[0].to_dict()
    prediction = predict(sample)

    assert prediction in [0, 1]

def proba_valid_range():
    """
    Fonction qui vérifie que predict_proba renvoie 
    une proba entre [0, 1]
    """
    data = load_breast_cancer(as_frame=True)
    X = data.data

    sample = X.iloc[0].to_dict()
    proba = predict_proba(sample)

    assert proba is not None
    assert all(0.0 <= p <= 1.0 for p in proba)