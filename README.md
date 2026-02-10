# Projet Fil Rouge - Data Science (FastAPI + Flask)

Bienvenue dans ce projet de Data Science modulaire, conçu pour illustrer l'architecture micro-services en Python. Ce projet sépare la logique métier complexe (Data Science, Machine Learning) de l'interface utilisateur.

---

## Architecture & Technologies

Le projet est divisé en deux parties principales qui communiquent via API REST :

1.  **Backend (FastAPI)** :
    *   **Rôle** : Moteur de calcul. Gère le traitement des données, l'entraînement des modèles et la génération de graphiques.
    *   **Technologies** : `FastAPI`, `Pandas`, `Scikit-learn`, `Plotly`, `Uvicorn`.
    *   **Structure** :
        *   `app/api/routers` : Points d'entrée de l'API (un par TP).
        *   `app/services` : Logique métier (Pipelines de nettoyage, modèles ML).
        *   `app/models` : Schémas Pydantic pour la validation des données.

2.  **Frontend (Flask)** :
    *   **Rôle** : Interface utilisateur web. Permet de configurer les traitements et de visualiser les résultats.
    *   **Technologies** : `Flask`, `Jinja2`, `Bootstrap 5`, `Plotly.js`.
    *   **Structure** :
        *   `flask_app/app.py` : Serveur web léger.
        *   `flask_app/templates` : Pages HTML dynamiques.

---

## Installation et Lancement

### Option 1 : Via Docker (Recommandé) ✨

La méthode la plus simple pour lancer tout l'environnement sans gérer les dépendances manuellement.

1.  Assurez-vous d'avoir **Docker** et **Docker Compose** installés.
2.  À la racine du projet, lancez :
    ```bash
    docker-compose up --build
    ```
3.  Accédez à l'application :
    *   **Frontend (Flask)** : [http://localhost:5000](http://localhost:5000)
    *   **Backend (FastAPI - Swagger UI)** : [http://localhost:8000/docs](http://localhost:8000/docs)
    *   **Jupyter Notebook** : [http://localhost:8888/tree](http://localhost:8888/tree)

![Accueil flask](Livrables/flask.png)
![Accueil flask](Livrables/TP5/tp5_flask.png)
![Accueil fastapi](Livrables/Accueil_fastapi.png)
![Accueil jupyter](Livrables/notebook.png)

### Option 2 : Lancement Local (Développement)

Si vous préférez lancer les services manuellement dans votre environnement Python.

1.  **Créer un environnement virtuel** et installer les dépendances :
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # Sur Windows: .venv/Scripts/activate
    pip install -r requirements.txt
    ```

2.  **Lancer le Backend (FastAPI)** dans un terminal :
    ```bash
    uvicorn app.main:app --reload --port 8000
    ```


3.  **Lancer le Frontend (Flask)** dans un *autre* terminal :
    ```bash
    # Sur Windows Powershell
    $env:API_BACKEND_URL="http://127.0.0.1:8000"
    python flask_app/app.py
    ```

---

## Détails des TPs

Le projet est structuré autour de 5 Travaux Pratiques (TPs) progressifs.

### 1. TP1 : Nettoyage de Données (Clean)
*   **Objectif** : Préparer un dataset brut pour l'analyse.
*   **Fonctionnalités** :
    *   Génération de données synthétiques bruitées.
    *   Imputation des valeurs manquantes (Moyenne, Médiane...).
    *   Traitement des outliers (Suppression, Clip).
    *   Encodage des variables catégorielles (One-Hot).

![Interface TP1 Clean](Livrables/TP1/dataset-generate.png)

### 2. TP2 : Analyse Exploratoire (EDA)
*   **Objectif** : Comprendre la structure des données via des statistiques et des visualisations.
*   **Fonctionnalités** :
    *   Calcul de statistiques descriptives (moyenne, écart-type, etc.).
    *   **Visualisations interactives** (Plotly) :
        *   Histogrammes (Distributions).
        *   Boxplots (Analyse par segment).
        *   Barplots (Fréquences).
    *   Matrice de corrélation.

![Interface TP2 EDA](Livrables/TP2/eda-summary.png)

### 3. TP3 : Analyse Multivariée (MV)
*   **Objectif** : Réduire la dimensionnalité et découvrir des structures cachées (clustering).
*   **Fonctionnalités** :
    *   **ACP (PCA)** : Analyse en Composantes Principales pour visualiser les données en 2D.
    *   **K-Means** : Algorithme de clustering non supervisé pour segmenter les données.


![Interface TP3 PCA/KMeans](Livrables/TP3/mv-pca-fit-transform.png)`

### 4. TP4 : Machine Learning Baseline (ML)
*   **Objectif** : Entraîner des modèles prédictifs supervisés.
*   **Fonctionnalités** :
    *   Choix du modèle : Régression Logistique ou Random Forest.
    *   Entraînement sur le dataset nettoyé.
    *   Affichage des métriques de performance (Accuracy, F1-Score, Matrice de confusion).
    *   Prédiction sur de nouvelles données.


![Interface TP4 ML](Livrables/TP4/ml-predict-log-reg.png)

### 5. TP5 : ML Avancé & Interprétabilité (ML2)
*   **Objectif** : Optimiser les modèles et expliquer leurs décisions.
*   **Fonctionnalités** :
    *   **Hyperparameter Tuning** : Recherche des meilleurs paramètres (Grid Search).
    *   **Explainability** : Comprendre pourquoi le modèle a pris une décision pour une instance donnée (feature importance locale).

![Interface TP5 Tuning](Livrables/TP5/ml2-tuning.png)`

---

## Structure du Projet

```bash
/
├── app/                    # Backend (FastAPI)
│   ├── api/                # Routes de l'API
│   │   ├── routers/        # Fichiers par TP (clean.py, eda.py...)
│   ├── services/           # Logique métier (Data Science)
│   ├── models/             # Schémas de données (Pydantic)
│   └── main.py             # Point d'entrée FastAPI
│
├── flask_app/              # Frontend (Flask)
│   ├── templates/          # Pages HTML (Jinja2)
│   └── app.py              # Serveur Flask
│
├── docker-compose.yml      # Orchestration des services
├── Dockerfile              # Image Docker unifiée
└── requirements.txt        # Dépendances Python
```
