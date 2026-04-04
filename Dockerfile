FROM python:3.11-slim

WORKDIR /app

# Dépendances
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Code source
COPY src/mlops_tp/ ./src/mlops_tp/

# Entraînement pendant le build
RUN cd src/mlops_tp && python train.py


#POrt pour l'API
ENV PORT=8080
EXPOSE 8080


# Utilisateur non root pour la sécurité
RUN useradd -m appuser
USER appuser


# Lancement de l'API
WORKDIR /app/src/mlops_tp
CMD uvicorn api:app --host 0.0.0.0 --port $PORT