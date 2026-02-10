from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Union

# Justification:
# Nous utilisons un modèle standard (BaseModel) pour définir l'enveloppe de communication.
# Cette structure garantit que tous les endpoints partagent le même format de réponse,
# facilitant ainsi l'intégration avec le frontend ou d'autres services.
# L'utilisation de 'search_version' dans les métadonnées permet de gérer les évolutions futures de l'API.

class MetaModel(BaseModel):
    dataset_id: Optional[str] = Field(None, description="Identifiant unique du dataset")
    cleaner_id: Optional[str] = Field(None, description="Identifiant unique du pipeline de nettoyage (si applicable)")
    model_id: Optional[str] = Field(None, description="Identifiant unique du modèle multivarié (PCA/KMeans) ou ML")
    schema_version: Optional[str] = Field("1.0", description="Version du schéma de données")

class StandardRequest(BaseModel):
    meta: Optional[MetaModel] = None
    data: Optional[List[Dict[str, Any]]] = None # Liste de dictionnaires (records)
    params: Optional[Dict[str, Any]] = None # Paramètres spécifiques à la tâche (clean, eda, ml...)

class StandardResponse(BaseModel):
    meta: Optional[MetaModel] = None
    result: Optional[Any] = None # Résultat principal (données transformées, identifiants...)
    report: Optional[Dict[str, Any]] = None # Rapport de qualité ou métriques
    artifacts: Optional[Dict[str, Any]] = None # Chemins vers les fichiers générés ou modèles sérialisés

# Modèles spécifiques pour la génération de données
class GenerateParams(BaseModel):
    phase: str = Field(..., description="Phase du projet (clean, eda, mv, ml, ml2)")
    seed: int = Field(42, description="Graine aléatoire pour la reproductibilité")
    n: int = Field(100, description="Nombre d'observations à générer")

class GenerateRequest(StandardRequest):
    params: GenerateParams 

# Modèles spécifiques pour le fit (nettoyage)
class CleanParams(BaseModel):
    impute_strategy: str = Field("mean", description="Stratégie d'imputation : mean | median")
    outlier_strategy: str = Field("clip", description="Stratégie pour les outliers : clip | remove")
    categorical_strategy: str = Field("one_hot", description="Encodage catégoriel : one_hot | ordinal")

class CleanFitRequest(StandardRequest):
    meta: MetaModel
    params: CleanParams

class CleanTransformRequest(StandardRequest):
    meta: MetaModel
    # params peut contenir des options d'exécution si nécessaire, mais cleaner_id est dans meta

# --- TP2 : Modèles spécifiques pour l'EDA ---

class EdaGroupByParams(BaseModel):
    by: List[str] = Field(..., description="Liste des colonnes de regroupement (catégorielles)")
    metrics: Dict[str, List[str]] = Field(..., description="Dictionnaire {colonne_numérique: [métriques]}")
    # Ex: metrics={"income": ["mean", "max"], "age": ["mean"]}

class EdaRequest(StandardRequest):
    meta: MetaModel
    # params est optionnel selon l'endpoint, ou typé spécifiquement ci-dessous

class EdaGroupByRequest(StandardRequest):
    meta: MetaModel
    params: EdaGroupByParams

class EdaPlotsParams(BaseModel):
    # Optionnel : définir quelles variables tracer, sinon plots par défaut
    histogram_vars: Optional[List[str]] = Field(None, description="Variables numériques pour histogrammes")
    boxplot_vars: Optional[List[str]] = Field(None, description="Variables numériques pour boxplots (split par segment)")
    barplot_vars: Optional[List[str]] = Field(None, description="Variables catégorielles pour barplots")

class EdaPlotsRequest(StandardRequest):
    meta: MetaModel
    params: Optional[EdaPlotsParams] = None

# --- TP3 : Modèles spécifiques pour MV (Multivarié) ---

class PcaFitTransformParams(BaseModel):
    n_components: int = Field(2, ge=2, le=5, description="Nombre de composantes principales (2 à 5)")
    scale: bool = Field(True, description="Normaliser les données avant PCA (StandardScaler)")

class PcaRequest(StandardRequest):
    meta: MetaModel
    params: PcaFitTransformParams

class KMeansFitParams(BaseModel):
    k: int = Field(3, ge=2, le=6, description="Nombre de clusters pour KMeans (2 à 6)")
    scale: bool = Field(True, description="Normaliser les données avant Clustering (StandardScaler)")

class KMeansRequest(StandardRequest):
    meta: MetaModel
    params: KMeansFitParams

# --- TP4 : Modèles spécifiques pour ML (Machine Learning Baseline) ---

class MlTrainParams(BaseModel):
    target_col: str = Field("target", description="Nom de la colonne cible")
    model_type: str = Field("logreg", description="Type de modèle : logreg | rf")
    test_size: float = Field(0.2, ge=0.1, le=0.5, description="Proportion du jeu de test (ex: 0.2 pour 20%)")
    seed: int = Field(42, description="Graine aléatoire pour le split train/test")

class MlTrainRequest(StandardRequest):
    meta: MetaModel
    params: MlTrainParams

class MlPredictRequest(StandardRequest):
    meta: MetaModel
    data: List[Dict[str, Any]] # Données à prédire (sans target)
    # model_id attendu dans meta

# --- TP5 : Modèles spécifiques pour ML Avancé (Tuning & Explainability) ---

class Ml2TuneParams(BaseModel):
    target_col: str = Field("target", description="Nom de la colonne cible")
    model_type: str = Field("logreg", description="Type de modèle : logreg | rf")
    search_type: str = Field("grid", description="Type de recherche : grid | random")
    cv: int = Field(3, ge=2, le=5, description="Nombre de plis pour la validation croisée")
    seed: int = Field(42, description="Graine aléatoire")

class Ml2TuneRequest(StandardRequest):
    meta: MetaModel
    params: Ml2TuneParams

class Ml2PermutationImportanceParams(BaseModel):
    n_repeats: int = Field(10, ge=2, le=50, description="Nombre de répétitions pour la permutation")
    target_col: Optional[str] = Field("target", description="Nom de la colonne cible (nécessaire si non stocké)")

class Ml2PermutationImportanceRequest(StandardRequest):
    meta: MetaModel
    params: Ml2PermutationImportanceParams

class Ml2ExplainInstanceRequest(BaseModel):
    meta: MetaModel
    data: Dict[str, Any] # Une seule instance (dictionnaire)
    params: Optional[Dict[str, Any]] = None
