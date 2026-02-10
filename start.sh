#!/bin/bash

# Démarrer FastAPI en arrière-plan
uvicorn app.main:app --host 0.0.0.0 --port 8000 &

# Démarrer Jupyter Notebook (sans token pour faciliter la démo, à sécuriser en prod)
jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token='' --NotebookApp.password=''
