import pandas as pd
import numpy as np
import uuid
from typing import Dict, Any, Tuple, Optional
from app.services.dataset_service import DatasetService
from app.models.schemas import CleanParams

# Stockage des pipelines entrainés (cleaners)
CLEANERS: Dict[str, Dict[str, Any]] = {}

class CleanService:
    
    @staticmethod
    def get_report(dataset_id: str) -> Dict[str, Any]:
        """
        Génère un rapport de qualité sur le dataset (état actuel).
        """
        df = DatasetService.get_dataset(dataset_id)
        
        # 1. Analyse des valeurs manquantes
        missing_report = df.isnull().sum().to_dict()
        missing_rate = (df.isnull().sum() / len(df)).to_dict()
        
        # 2. Analyse des doublons
        n_duplicates = df.duplicated().sum()
        
        # 3. Analyse des outliers (méthode IQR simple pour les numériques)
        # Justification : L'IQR est robuste aux outliers extrêmes pour la détection
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outliers_report = {}
        for col in numeric_cols:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            outliers_count = df[(df[col] < lower_bound) | (df[col] > upper_bound)].shape[0]
            outliers_report[col] = outliers_count
            
        # 4. Détection de types (basique)
        types_report = df.dtypes.apply(lambda x: str(x)).to_dict()
            
        return {
             "rows": len(df),
             "columns": list(df.columns),
             "missing_values": missing_report,
             "missing_rates": missing_rate,
             "duplicates": int(n_duplicates),
             "outliers_detected": outliers_report,
             "types": types_report
        }

    @staticmethod
    def fit(dataset_id: str, params: CleanParams) -> Tuple[str, Dict[str, Any]]:
        """
        Apprend les règles de nettoyage (imputation, seuils outliers) sur le dataset.
        """
        raw_df = DatasetService.get_dataset(dataset_id)
        df = raw_df.copy()
        
        # Étape préliminaire : Conversion forcée en numérique pour le calcul des statistiques
        # Justification : Pour calculer une moyenne/médiane correcte, il faut ignorer les valeurs non-numériques ("oops")
        # On ne modifie pas le dataset original, juste une copie pour apprendre les stats
        numeric_cols = ["x1", "x2", "x3"]
        for col in numeric_cols:
            if col in df.columns:
                 df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # 1. Règles d'imputation
        impute_rules = {}
        for col in numeric_cols:
            if col in df.columns:
                if params.impute_strategy == "mean":
                    value = df[col].mean()
                elif params.impute_strategy == "median":
                    value = df[col].median()
                else:
                    value = 0 # Fallback
                impute_rules[col] = float(value) if not np.isnan(value) else 0.0

        # Mode pour les catégorielles (segment)
        if "segment" in df.columns:
             mode_series = df["segment"].mode()
             if not mode_series.empty:
                 impute_rules["segment"] = str(mode_series[0])
             else:
                 impute_rules["segment"] = "Missing"

        # 2. Règles Outliers (seuils)
        outlier_rules = {}
        if params.outlier_strategy in ["clip", "remove"]:
             for col in numeric_cols:
                if col in df.columns:
                    q1 = df[col].quantile(0.25)
                    q3 = df[col].quantile(0.75)
                    iqr = q3 - q1
                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr
                    outlier_rules[col] = {"lower": float(lower), "upper": float(upper)}

        # Sauvegarde du pipeline
        cleaner_id = str(uuid.uuid4())
        pipeline = {
            "params": params.dict(), # On garde les hyperparamètres
            "impute_rules": impute_rules,
            "outlier_rules": outlier_rules,
            "numeric_cols": numeric_cols,
            "categorical_cols": ["segment"]
        }
        CLEANERS[cleaner_id] = pipeline
        
        return cleaner_id, pipeline

    @staticmethod
    def transform(dataset_id: str, cleaner_id: str) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Applique le pipeline de nettoyage stocké.
        """
        if cleaner_id not in CLEANERS:
             raise ValueError(f"Cleaner {cleaner_id} introuvable.")
        
        pipeline = CLEANERS[cleaner_id]
        params = pipeline["params"]
        impute_rules = pipeline["impute_rules"]
        outlier_rules = pipeline["outlier_rules"]
        
        raw_df = DatasetService.get_dataset(dataset_id)
        df = raw_df.copy()
        
        counters = {"imputations": 0, "outliers_processed": 0, "duplicates_removed": 0}
        
        # 1. Suppression des doublons
        initial_len = len(df)
        df.drop_duplicates(inplace=True)
        counters["duplicates_removed"] = initial_len - len(df)
        
        # 2. Conversion de types et Imputation
        # Numériques
        for col in pipeline["numeric_cols"]:
            if col in df.columns:
                # Conversion "oops" -> NaN
                # Justification : Robustesse du pipeline en production
                df[col] = pd.to_numeric(df[col], errors='coerce')
                
                # Comptage des NaN avant imputation
                n_na = df[col].isna().sum()
                counters["imputations"] += int(n_na)
                
                # Application de la règle apprise
                fill_val = impute_rules.get(col, 0)
                df[col].fillna(fill_val, inplace=True)
        
        # Catégorielles
        for col in pipeline["categorical_cols"]:
            if col in df.columns:
                n_na = df[col].isna().sum()
                counters["imputations"] += int(n_na)
                fill_val = impute_rules.get(col, "Missing")
                df[col].fillna(fill_val, inplace=True)
        
        # 3. Gestion des Outliers
        if params["outlier_strategy"] == "clip":
            for col, thresholds in outlier_rules.items():
                if col in df.columns:
                    lower, upper = thresholds["lower"], thresholds["upper"]
                    # Comptage
                    n_out = df[(df[col] < lower) | (df[col] > upper)].shape[0]
                    counters["outliers_processed"] += int(n_out)
                    # Clip
                    df[col] = df[col].clip(lower=lower, upper=upper)
                    
        elif params["outlier_strategy"] == "remove":
            # On supprime les lignes qui ont AU MOINS UN outlier
            mask = pd.Series(False, index=df.index)
            for col, thresholds in outlier_rules.items():
                if col in df.columns:
                    lower, upper = thresholds["lower"], thresholds["upper"]
                    col_mask = (df[col] < lower) | (df[col] > upper)
                    mask = mask | col_mask
            
            n_out = mask.sum()
            counters["outliers_processed"] += int(n_out)
            df = df[~mask]
            
        # 4. Encodage Catégoriel (Basic implementation for Clean phase)
        # Note: Le prompt demande "categorical_strategy: one_hot | ordinal"
        # Normalement cela fait partie du Feature Engineering, mais c'est demandé dans le fit du Clean.
        if params["categorical_strategy"] == "one_hot":
            # Justification : get_dummies est simple et efficace pour peu de catégories
            df = pd.get_dummies(df, columns=["segment"], prefix="segment", dummy_na=False) # NaNs déjà traités
        elif params["categorical_strategy"] == "ordinal":
            # Mapping simple A=0, B=1, ...
            mapping = {val: idx for idx, val in enumerate(sorted(df["segment"].unique()))}
            df["segment"] = df["segment"].map(mapping)
            
        return counters, df
