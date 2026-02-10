import sys
import os

# Ajout du dossier parent au PYTHONPATH pour permettre l'exécution directe du script
# Cela permet de résoudre les imports absolus "from app..." même si on lance "python app/main.py"
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from app.api.routers import dataset, clean, eda, mv, ml, ml2

# Justification:
# Point d'entrée de l'application FastAPI.
# Nous définissons ici les méta-données de l'API (titre, version) et incluons les différents routeurs.
# La redirection de la racine vers /docs facilite l'utilisation immédiate.

app = FastAPI(
    title="FastAPI - Parcours Data Scientist",
    description="API pédagogique pour le parcours Data Scientist (TP1 - Nettoyage)",
    version="1.0.0"
)

# Inclusion des routeurs
app.include_router(dataset.router)
app.include_router(clean.router)
app.include_router(eda.router)
app.include_router(mv.router)
app.include_router(ml.router)
app.include_router(ml2.router)

@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")

if __name__ == "__main__":
    import uvicorn
    # Lancement local pour le développement
    # Note: reload=True fonctionne mieux avec uvicorn en ligne de commande "uvicorn app.main:app --reload"
    # Mais ici on garde la possibilité de lancer le script directement.
    uvicorn.run(app, host="127.0.0.1", port=8000)
