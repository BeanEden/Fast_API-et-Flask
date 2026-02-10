import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json
from typing import Dict, Any, List, Optional
from app.services.dataset_service import DatasetService

class EdaService:
    @staticmethod
    def get_summary(dataset_id: str) -> Dict[str, Any]:
        """
        Génère les statistiques descriptives pour chaque variable.
        Count, Mean, Std, Min, Quantiles, Max, Missing Rate.
        """
        df = DatasetService.get_dataset(dataset_id)
        
        # Sélection des numériques
        numeric_df = df.select_dtypes(include=[np.number])
        summary = numeric_df.describe(percentiles=[0.25, 0.5, 0.75]).T
        
        # Ajout du taux de valeurs manquantes pour TOUTES les colonnes
        missing_rates = df.isnull().mean()
        
        # Formatage du résultat
        # Justification : Transformer le DataFrame describe() en dict propre pour l'API
        stats = {}
        for col in numeric_df.columns:
            col_stats = summary.loc[col].to_dict()
            col_stats["missing_rate"] = missing_rates[col]
            stats[col] = col_stats
            
        # Pour les non-numériques, on donne juste missing rate, count unique et top
        cat_cols = df.select_dtypes(exclude=[np.number]).columns
        for col in cat_cols:
            stats[col] = {
                "count": int(df[col].count()),
                "unique": int(df[col].nunique()),
                "missing_rate": missing_rates[col],
                "top": str(df[col].mode()[0]) if not df[col].mode().empty else None,
                "freq": int(df[col].value_counts().iloc[0]) if not df[col].value_counts().empty else 0
            }
            
        # On peut aussi retourner directement le raw summary as records if needed by frontend
        # Mais le format dict {col: stats} est plus pratique pour afficher colonne par colonne
        return stats

    @staticmethod
    def get_groupby(dataset_id: str, by: List[str], metrics: Dict[str, List[str]]) -> List[Dict[str, Any]]:
        """
        Agrège les données selon les colonnes 'by' et applique les 'metrics'.
        """
        df = DatasetService.get_dataset(dataset_id)
        
        # Validation des colonnes de regroupement
        missing_cols = [col for col in by if col not in df.columns]
        if missing_cols:
            # On retourne une erreur explicite pour guider l'utilisateur
            raise ValueError(f"Colonnes de regroupement manquantes: {missing_cols}")
            
        # Préparation du dictionnaire d'agrégation
        agg_dict = {}
        valid_numeric_cols = df.select_dtypes(include=[np.number]).columns
       
        for col, funcs in metrics.items():
            if col not in df.columns:
                 # On ignore silencieusement ou on log, ici on continue
                 continue 
            if col not in valid_numeric_cols and any(f in ['mean', 'median', 'std', 'sum'] for f in funcs):
                 # On ne peut pas faire de moyenne sur du texte
                 continue

            agg_dict[col] = funcs
            
        if not agg_dict:
            raise ValueError("Aucune métrique valide pour les colonnes numériques disponibles.")

        # Agrégation
        # as_index=False pour garder les colonnes de groupement comme colonnes normales
        grouped = df.groupby(by, as_index=False).agg(agg_dict)
        
        # Aplatir les colonnes MultiIndex si nécessaire (pandas < 2.0 ou config spécifique)
        if isinstance(grouped.columns, pd.MultiIndex):
            new_cols = []
            for col in grouped.columns:
                if isinstance(col, tuple):
                    if col[1]:
                        new_cols.append(f"{col[0]}_{col[1]}")
                    else:
                        new_cols.append(col[0])
                else:
                    new_cols.append(col)
            grouped.columns = new_cols
        else:
             # Si agg a produit un seul niveau ou si on a géré manuellement
             pass
        
        return DatasetService.convert_to_serializable(grouped)

    @staticmethod
    def get_correlation(dataset_id: str) -> Dict[str, Any]:
        """
        Calcule la matrice de corrélation (Pearson) et les paires les plus corrélées.
        """
        df = DatasetService.get_dataset(dataset_id)
        numeric_df = df.select_dtypes(include=[np.number])
        
        if numeric_df.empty:
            return {"matrix": {}, "top_pairs": []}

        # Matrice de corrélation
        # Justification : Pearson est standard pour les relations linéaires
        # fillna(0) avant corr si nécessaire, mais corr ignore les NaNs par paire
        corr_matrix = numeric_df.corr(method='pearson')
        
        # Top paires (absolues)
        # On prend le triangle supérieur pour éviter les doublons (A-B et B-A) et la diagonale
        # Utilisation de np.triu et stack
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        
        # .where met NaN là où le masque est False, stack drop les NaNs
        corr_stacked = corr_matrix.where(mask).stack().reset_index()
        corr_stacked.columns = ['var1', 'var2', 'correlation']
        corr_stacked['abs_correlation'] = corr_stacked['correlation'].abs()
        
        top_pairs = corr_stacked.sort_values(by='abs_correlation', ascending=False).head(10)
        
        # Conversion pour JSON
        # La matrice est un DataFrame, to_dict() donne {col: {row: val}}
        # On remplace les NaN potentiels (si écart type nul) par None
        matrix_dict = corr_matrix.replace({np.nan: None}).to_dict()
        top_pairs_list = top_pairs.drop(columns=['abs_correlation']).to_dict(orient='records')

        return {
            "matrix": matrix_dict,
            "top_pairs": top_pairs_list
        }

    @staticmethod
    def get_plots(dataset_id: str, params: Optional[Any] = None) -> Dict[str, Any]:
        """
        Génère les graphiques demandés au format JSON Plotly.
        """
        df = DatasetService.get_dataset(dataset_id)
        artifacts = {}
        
        hist_vars = getattr(params, 'histogram_vars', None) if params else None
        box_vars = getattr(params, 'boxplot_vars', None) if params else None
        bar_vars = getattr(params, 'barplot_vars', None) if params else None

        # 1. Histogrammes (Distribution)
        # Par défaut : toutes les numériques
        targets = hist_vars if hist_vars else df.select_dtypes(include=[np.number]).columns.tolist()
        for col in targets:
            if col in df.columns:
                # Titre explicite pour l'utilisateur
                fig = px.histogram(df, x=col, title=f"Distribution de {col}", template="plotly_white")
                artifacts[f"hist_{col}"] = json.loads(fig.to_json())
        
        # 2. Boxplots (Distribution par segment)
        # Par défaut : numérique par 'segment' (si existe) ou global si pas de segment
        if True: # Always try to generate boxplots if requested
            targets = box_vars if box_vars else df.select_dtypes(include=[np.number]).columns.tolist()
            for col in targets:
                if col in df.columns:
                    if "segment" in df.columns:
                        fig = px.box(df, x="segment", y=col, title=f"{col} par Segment", template="plotly_white")
                        artifacts[f"box_{col}_by_segment"] = json.loads(fig.to_json())
                    else:
                        fig = px.box(df, y=col, title=f"Boxplot de {col}", template="plotly_white")
                        artifacts[f"box_{col}"] = json.loads(fig.to_json())
        
        # 3. Barplots (Catégorielles/Qualitatives)
        # Par défaut : toutes les catégorielles
        targets = bar_vars if bar_vars else df.select_dtypes(include=['object', 'category']).columns.tolist()
        for col in targets:
            if col in df.columns:
                # On compte d'abord pour un barplot propre (plus performant que de laisser plotly compter si n grand)
                counts = df[col].value_counts().reset_index()
                counts.columns = [col, 'count']
                fig = px.bar(counts, x=col, y='count', title=f"Fréquence de {col}", template="plotly_white")
                artifacts[f"bar_{col}"] = json.loads(fig.to_json())
                
        return artifacts
