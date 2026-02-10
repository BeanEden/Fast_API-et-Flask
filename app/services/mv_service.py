import pandas as pd
import numpy as np
import uuid
from typing import Dict, Any, Tuple, Optional
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score

from app.services.dataset_service import DatasetService

MODELS: Dict[str, Any] = {}

class MultivariateService:
    @staticmethod
    def _prepare_data(dataset_id: str, impute_strategy: str = 'mean', scale: bool = True) -> Tuple[pd.DataFrame, Any, Any]:
        """
        Prépare les données pour l'analyse multivariée :
        1. Sélection des numériques uniquement
        2. Imputation des valeurs manquantes (Obligatoire pour scikit-learn)
        3. Scaling (StandardScaler) si demandé
        """
        df = DatasetService.get_dataset(dataset_id)
        
        # Sélection numériques
        X_raw = df.select_dtypes(include=[np.number])
        col_names = X_raw.columns
        
        # Imputation
        # Justification : Scikit-learn ne gère pas nativement les NaNs dans PCA/KMeans
        imputer = SimpleImputer(strategy=impute_strategy)
        X_imputed = imputer.fit_transform(X_raw)
        
        # Scaling
        scaler = None
        if scale:
            # Justification : PCA est sensible à la variance (échelle), KMeans aux distances euclidiennes
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_imputed)
            X_final = pd.DataFrame(X_scaled, columns=col_names)
        else:
            X_final = pd.DataFrame(X_imputed, columns=col_names)
            
        return X_final, imputer, scaler

    @staticmethod
    def fit_transform_pca(dataset_id: str, n_components: int, scale: bool) -> Tuple[str, Dict[str, Any]]:
        """
        Réalise une ACP (PCA) et retourne les résultats interprétables.
        """
        X, _, _ = MultivariateService._prepare_data(dataset_id, scale=scale)
        
        # PCA
        pca = PCA(n_components=n_components)
        X_pca = pca.fit_transform(X)
        
        # Résultats structurés
        feature_names = X.columns.tolist()
        components_df = pd.DataFrame(pca.components_, columns=feature_names, index=[f"PC{i+1}" for i in range(n_components)])
        
        # Loadings interprétables : quelles variables pèsent le plus sur chaque axe ?
        # On calcule aussi la contribution absolue pour le ranking
        loadings = []
        for i in range(n_components):
            pc_name = f"PC{i+1}"
            # On trie par contribution absolue décroissante pour ce PC
            sorted_comp = components_df.loc[pc_name].abs().sort_values(ascending=False)
            top_vars = sorted_comp.head(3).index.tolist() # Top 3 variables descriptives
            loadings.append({
                "component": pc_name,
                "explained_variance": float(pca.explained_variance_ratio_[i]),
                "top_features": top_vars,
                "vector": components_df.loc[pc_name].to_dict()
            })

        # Projection (coordonnées des individus)
        projection = pd.DataFrame(X_pca, columns=[f"PC{i+1}" for i in range(n_components)])
        
        model_id = str(uuid.uuid4())
        MODELS[model_id] = {"type": "pca", "model": pca, "X": X} # On garde X pour le rapport si besoin
        
        return model_id, {
            "n_components": n_components,
            "total_variance_explained": float(np.sum(pca.explained_variance_ratio_)),
            "loadings": loadings,
            "projection_sample": DatasetService.convert_to_serializable(projection.head(50)) # Sample pour éviter payload énorme
        }

    @staticmethod
    def fit_predict_kmeans(dataset_id: str, k: int, scale: bool) -> Tuple[str, Dict[str, Any]]:
        """
        Réalise un Clustering K-Means.
        """
        X, _, _ = MultivariateService._prepare_data(dataset_id, scale=scale)
        
        kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
        labels = kmeans.fit_predict(X)
        
        # Silhouette Score
        # Justification : Mesure interne de qualité du clustering (-1 à 1)
        # Si trop de points, on sample pour la performance
        if len(X) > 1000:
            sil_score = silhouette_score(X.sample(1000, random_state=42), labels[X.sample(1000, random_state=42).index])
        else:
            sil_score = silhouette_score(X, labels)
            
        # Centroids interprétables
        centroids_df = pd.DataFrame(kmeans.cluster_centers_, columns=X.columns)
        centroids_list = DatasetService.convert_to_serializable(centroids_df)
        
        # Distribution des clusters
        counts = pd.Series(labels).value_counts().sort_index().to_dict()
        
        model_id = str(uuid.uuid4())
        MODELS[model_id] = {"type": "kmeans", "model": kmeans, "labels": labels}
        
        return model_id, {
            "k": k,
            "silhouette_score": float(sil_score),
            "cluster_distribution": counts,
            "centroids": centroids_list,
            "labels_sample": [int(l) for l in labels[:50]] # Int natif pour JSON
        }

    @staticmethod
    def get_report(dataset_id: str) -> Dict[str, Any]:
        """
        Rapport rapide sur la structure multivariée.
        """
        df = DatasetService.get_dataset(dataset_id)
        numeric_df = df.select_dtypes(include=[np.number])
        
        # Matrice de corrélation pour détecter la colinéarité
        corr_matrix = numeric_df.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        # Paires > 0.8
        high_corr_pairs = []
        for col in upper.columns:
            for idx in upper.index:
                val = upper.loc[idx, col]
                if val > 0.8:
                    high_corr_pairs.append(f"{idx} <-> {col} ({val:.2f})")
                    
        return {
            "n_samples": len(df),
            "n_numeric_features": len(numeric_df.columns),
            "high_colinearity_detected": len(high_corr_pairs) > 0,
            "colinearity_details": high_corr_pairs,
            "recommendation": "PCA utile pour réduire la colinéarité" if high_corr_pairs else "Clustering direct possible"
        }
