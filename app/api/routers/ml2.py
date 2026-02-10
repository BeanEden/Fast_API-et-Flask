from fastapi import APIRouter, HTTPException, Path
from typing import Dict, Any, List

from app.services.ml2_service import MlAdvancedService
from app.models.schemas import (
    StandardResponse, MetaModel, Ml2TuneRequest, Ml2PermutationImportanceRequest, Ml2ExplainInstanceRequest
)

router = APIRouter(prefix="/ml2", tags=["Machine Learning Advanced"])

@router.post("/tune", response_model=StandardResponse, summary="Optimiser les hyperparamètres (CV)")
async def tune_model(request: Ml2TuneRequest):
    """
    Lance une recherche d'hyperparamètres (Grid ou Random) avec validation croisée.
    Retourne la meilleure configuration et l'historique de recherche.
    """
    try:
        dataset_id = request.meta.dataset_id
        if not dataset_id:
             raise HTTPException(status_code=400, detail="dataset_id requis dans meta")
            
        params = request.params
        best_model_id, result_summary, metadata, artifacts = MlAdvancedService.tune_model(
            dataset_id, 
            target_col=params.target_col,
            model_type=params.model_type,
            search_type=params.search_type,
            cv=params.cv,
            seed=params.seed
        )
        
        return StandardResponse(
            meta=MetaModel(dataset_id=dataset_id, model_id=best_model_id),
            result=result_summary,
            artifacts=artifacts,
            report={"status": "Tuning completed", "best_score": result_summary['best_f1_cv']}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/feature-importance/{model_id}", response_model=StandardResponse, summary="Importance globale des features")
async def get_feature_importance(model_id: str = Path(..., description="ID du modèle")):
    """
    Retourne l'importance intrinsèque des features (Coefficients LogReg ou Gini Importance RF).
    """
    try:
        importances = MlAdvancedService.get_feature_importance(model_id)
        
        return StandardResponse(
            meta=MetaModel(model_id=model_id),
            result=importances,
            report={"features_count": len(importances)}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/permutation-importance", response_model=StandardResponse, summary="Importance par permutation (Robuste)")
async def get_permutation_importance(request: Ml2PermutationImportanceRequest):
    """
    Calcule l'importance des variables en les mélangeant une par une et en mesurant la baisse de performance.
    C'est une méthode modèle-agnostique plus fiable que l'importance native.
    """
    try:
        model_id = request.meta.model_id
        if not model_id:
             raise HTTPException(status_code=400, detail="model_id requis dans meta")
            
        # target_col est récupéré depuis les métadonnées du modèle si possible, sinon params
        importances = MlAdvancedService.get_permutation_importance(
            model_id, 
            n_repeats=request.params.n_repeats
        )
        
        return StandardResponse(
            meta=MetaModel(model_id=model_id),
            result=importances,
            report={"method": "permutation_importance_sklearn"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/explain-instance", response_model=StandardResponse, summary="Explication locale d'une prédiction")
async def explain_instance(request: Ml2ExplainInstanceRequest):
    """
    Tente d'expliquer pourquoi le modèle a prédit une certaine classe pour UNE instance donnée.
    Pour LogReg, décompose la somme pondérée (feature * coeff).
    Pour RF, retourne une explication simplifiée ou note l'absence de SHAP.
    """
    try:
        model_id = request.meta.model_id
        if not model_id:
             raise HTTPException(status_code=400, detail="model_id requis dans meta")
            
        explanation = MlAdvancedService.explain_instance(model_id, request.data)
        
        return StandardResponse(
            meta=MetaModel(model_id=model_id),
            result=explanation,
            report={"type": "local_explanation"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
