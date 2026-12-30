# Image de départ : Python 3.12 sur un Linux minimal (slim), pour une image plus légère.
FROM python:3.12-slim

# Toutes les commandes suivantes s'exécutent dans /app, à l'intérieur du conteneur.
WORKDIR /app

# Les dépendances sont copiées et installées AVANT le code. Docker garde cette étape en cache :
# modifier le code ne relance pas l'installation, seul un changement de requirements.txt le fait.
COPY requirements.txt .
# --no-cache-dir évite de garder les archives téléchargées dans l'image.
RUN pip install --no-cache-dir -r requirements.txt

# On copie uniquement ce qui sert à l'application et aux tests, sans les notebooks ni les rapports.
COPY src/ src/
COPY app/ app/
COPY tests/ tests/
COPY models/ models/
COPY data/ data/

# Les tests tournent pendant la construction : si un seul échoue, l'image n'est pas créée.
RUN python -m pytest -q tests

# Indique le port utilisé par Streamlit. C'est "docker run -p 8501:8501" qui l'ouvre vraiment.
EXPOSE 8501
# Commande lancée au démarrage du conteneur. L'adresse 0.0.0.0 accepte les connexions venues de l'extérieur du conteneur.
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
