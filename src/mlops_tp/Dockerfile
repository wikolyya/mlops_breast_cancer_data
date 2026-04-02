FROM python:3.13
WORKDIR /mlops_breast_cancer_data

# Dépendances d'application
COPY requierements.txt ./
RUN pip install --no-cache-dir -r requierements.txt

# Copy source code
COPY src/mlops_tp/ ./src/mlops_tp/

# Artefacts (modèle entraîné à inclure avant de builder)
COPY src/mlops_tp/artifacts/ ./src/mlops_tp/artifacts/

# Port que l'on peut configurer
ENV PORT=8080
EXPOSE ${PORT}



# App user
RUN useradd -m app
USER app

# Lancement de l'API depuis le bon répertoire
WORKDIR /src/mlops_tp
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "${PORT}"]