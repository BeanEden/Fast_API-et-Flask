import pandas as pd
import numpy as np
import uuid
from typing import Dict, Any, Tuple

# Stockage en mémoire pour simplifier le TP
# Dans un projet réel, nous utiliserions une base de données (PostgreSQL, MongoDB) ou un stockage objet (S3)
DATASETS: Dict[str, pd.DataFrame] = {}

class DatasetService:
    @staticmethod
    def generate_dataset(phase: str, seed: int, n: int) -> Tuple[str, pd.DataFrame]:
        """
        Génère un dataset synthétique avec des défauts contrôlés.
        """
        np.random.seed(seed)
        
        if phase == "clean":
            # 1. Génération des données de base
            # Nous utilisons numpy pour générer des données numériques
            data = {
                "x1": np.random.normal(loc=10, scale=2, size=n),
                "x2": np.random.uniform(low=0, high=100, size=n),
                "x3": np.random.randint(1, 10, size=n),
                "segment": np.random.choice(["A", "B", "C"], size=n),
                "target": np.random.choice([0, 1], size=n)
            }
            df = pd.DataFrame(data)
            
            # 2. Injection de défauts (Missing values, Duplicates, Outliers, Broken Types)
            
            # Missing Values (10-20%)
            # Justification : Simuler des données réelles incomplètes
            for col in ["x1", "x2", "x3", "segment"]:
                mask = np.random.rand(n) < np.random.uniform(0.1, 0.2)
                df.loc[mask, col] = np.nan
            
            # Duplicates (1-5%)
            # Justification : Les doublons sont fréquents lors de l'agrégation de sources multiples
            n_duplicates = int(n * np.random.uniform(0.01, 0.05))
            duplicates = df.sample(n=n_duplicates, random_state=seed)
            df = pd.concat([df, duplicates], ignore_index=True)
            
            # Outliers (1-3%)
            # Justification : Présence de valeurs aberrantes (bruit de mesure, erreurs de saisie)
            # Nous modifions x1 pour avoir des valeurs extrêmes
            n_outliers = int(n * np.random.uniform(0.01, 0.03))
            outlier_indices = np.random.choice(df.index, size=n_outliers, replace=False)
            df.loc[outlier_indices, "x1"] = df.loc[outlier_indices, "x1"] * 10
            
            # Types cassés (Broken Types) dans x2
            # Justification : Erreurs de formatage ou de parsing fréquentes dans les CSV
            # Injection de chaines de caractères "oops" dans une colonne numérique
            n_broken = int(n * 0.02) # ~2%
            broken_indices = np.random.choice(df.index, size=n_broken, replace=False)
            # Force conversion to object type to allow mixed types (numeric + string)
            df["x2"] = df["x2"].astype(object)
            df.loc[broken_indices, "x2"] = "oops"

        elif phase == "eda":
            # --- TP2 : Données EDA ---
            # Numériques : age, income, spend, visits
            # Catégorielles : segment, channel
            # Cible : churn (0/1)
            
            # Justification : L'âge suit souvent une distribution non uniforme, income est log-normal
            ages = np.random.choice(range(18, 75), size=n)
            incomes = np.random.lognormal(mean=10.5, sigma=0.5, size=n) # Moyenne ~40k
            spends = incomes * np.random.uniform(0.1, 0.5, size=n)
            visits = np.random.poisson(lam=5, size=n)
            segments = np.random.choice(["A", "B", "C"], p=[0.2, 0.5, 0.3], size=n)
            channels = np.random.choice(["web", "store", "app"], size=n)
            churn = np.random.choice([0, 1], p=[0.8, 0.2], size=n)
            
            df = pd.DataFrame({
                "age": ages,
                "income": incomes,
                "spend": spends,
                "visits": visits,
                "segment": segments,
                "channel": channels,
                "churn": churn
            })
            
            # --- Injection de défauts EDA ---
            # NA légers (5-10%)
            cols_with_na = ["age", "income", "visits"]
            for col in cols_with_na:
                mask = np.random.rand(n) < np.random.uniform(0.05, 0.10)
                df.loc[mask, col] = np.nan
            
            # Outliers sur income (1-2%)
            # Justification : Quelques revenus exceptionnels ou erreurs
            n_outliers = int(n * np.random.uniform(0.01, 0.02))
            outlier_idx = np.random.choice(df.index, size=n_outliers, replace=False)
            # On multiplie par 5 pour créer des outliers visibles
            df.loc[outlier_idx, "income"] = df.loc[outlier_idx, "income"] * 5
            
        elif phase == "mv":
            # --- TP3 : Données Multivariées (MV) ---
            # 8 variables numériques : x1..x8
            # Structure : 3 clusters simulés + colinéarité
            # Justification : Simuler des données adaptées à la PCA (colinéarité) et au Clustering (clusters distincts)
            
            # On génère 3 clusters centroids
            centroids = [
                np.array([10, 10, 10, 10]),
                np.array([20, 20, 20, 20]),
                np.array([50, 50, 50, 50])
            ]
            
            # Assignation aléatoire aux clusters
            cluster_assignments = np.random.choice([0, 1, 2], size=n)
            
            # Génération x1..x4 autour des centroids
            X_base = np.array([centroids[c] for c in cluster_assignments])
            noise = np.random.normal(0, 2, size=(n, 4))
            X = X_base + noise
            
            df = pd.DataFrame(X, columns=["x1", "x2", "x3", "x4"])
            
            # Génération x5..x8 avec colinéarité
            # x5 fortement corrélé à x1
            df["x5"] = df["x1"] * 2 + np.random.normal(0, 1, size=n)
            # x6 fortement corrélé à x2
            df["x6"] = df["x2"] * 0.5 + np.random.normal(0, 1, size=n)
            # x7 bruit pur
            df["x7"] = np.random.normal(0, 10, size=n)
            # x8 bruit uniforme
            df["x8"] = np.random.uniform(0, 100, size=n)
            
            # Injection de NA faibles (2-5%)
            # Justification : Comme demandé, pas de target, mais quelques trous
            for col in df.columns:
                mask = np.random.rand(n) < np.random.uniform(0.02, 0.05)
                df.loc[mask, col] = np.nan
        
        elif phase == "ml":
            # --- TP4 : Données Machine Learning Baseline ---
            # Numériques : x1..x6 (mélange de features informatives et de bruit)
            # Catégorielle : segment (A/B/C)
            # Cible : target (0/1)
            # Déséquilibre : P(Y=1) ~ 30%
            
            # Justification : x1 et x2 sont discriminants, x3 est corrélé, x4..x6 sont du bruit
            x1 = np.random.normal(0, 1, size=n)
            x2 = np.random.normal(5, 2, size=n)
            # x3 corrélé à x1
            x3 = x1 * 0.5 + np.random.normal(0, 0.5, size=n)
            # Bruit pur
            x4 = np.random.normal(100, 10, size=n)
            x5 = np.random.uniform(0, 1, size=n)
            x6 = np.random.randint(0, 100, size=n)
            
            segments = np.random.choice(["A", "B", "C"], size=n)
            
            # Target generation
            # Logits = combinaison linéaire de x1, x2 et segment
            segment_effect = np.where(segments == "A", 1, np.where(segments == "B", -1, 0))
            logits = 2 * x1 - 0.5 * x2 + segment_effect + np.random.normal(0, 1, size=n)
            
            # Seuil pour avoir ~30% de 1
            threshold = np.percentile(logits, 70)
            target = (logits > threshold).astype(int)
            
            df = pd.DataFrame({
                "x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5, "x6": x6,
                "segment": segments,
                "target": target
            })
            
        else:
            raise ValueError(f"Phase {phase} non supportée pour le moment.")
        
        # Sauvegarde en mémoire
        dataset_id = str(uuid.uuid4())
        DATASETS[dataset_id] = df
        
        return dataset_id, df

    @staticmethod
    def get_dataset(dataset_id: str) -> pd.DataFrame:
        if dataset_id not in DATASETS:
            raise KeyError(f"Dataset {dataset_id} introuvable.")
        return DATASETS[dataset_id]

    @staticmethod
    def save_dataset(df: pd.DataFrame) -> str:
        """
        Sauvegarde un DataFrame arbitraire et retourne son ID.
        Utile pour sauvegarder les résultats de transformations.
        """
        new_id = str(uuid.uuid4())
        DATASETS[new_id] = df
        return new_id

    @staticmethod
    def convert_to_serializable(df: pd.DataFrame) -> Any:
        # Justification : Les DataFrames contiennent des types numpy (int64, float64) non sérialisables par défaut en JSON
        # Nous convertissons en types Python standard ou en dict
        # Remplacer NaN par None pour le JSON standard
        return df.replace({np.nan: None}).to_dict(orient="records")
