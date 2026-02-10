FROM python:3.9-slim

WORKDIR /app

# Installation des dépendances
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie du code
COPY . .

# Exposition des ports pour API et Jupyter
EXPOSE 8000
EXPOSE 8888

# Script de démarrage pour lancer les deux services (API + Jupyter)
# On utilise un script shell pour lancer en tâche de fond
COPY start.sh .
RUN chmod +x start.sh

CMD ["./start.sh"]
