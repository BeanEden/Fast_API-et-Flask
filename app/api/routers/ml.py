from fastapi import APIRouter, HTTPException, Path
from typing import Dict, Any, List

from app.services.ml_service import MlService
from app.models.schemas import (
    StandardResponse, MetaModel, MlTrainRequest, MlPredictRequest
)

router = APIRouter(prefix="/ml", tags=["Machine Learning"])

@router.post("/train", response_model=StandardResponse, summary="Entraîner un modèle baseline")
async def train_model(request: MlTrainRequest):
    """
    Entraîne un modèle supervisé (LogReg ou RandomForest) sur le dataset spécifié.
    Retourne les métriques de performance sur le jeu de test.
    """
    try:
        dataset_id = request.meta.dataset_id
        if not dataset_id:
             raise HTTPException(status_code=400, detail="dataset_id requis dans meta")
            
        params = request.params
        model_id, result_summary, metadata, artifacts = MlService.train_model(
            dataset_id, 
            params.target_col, 
            params.model_type, 
            params.test_size, 
            params.seed
        )
        
        return StandardResponse(
            meta=MetaModel(dataset_id=dataset_id, model_id=model_id),
            result=result_summary,
            artifacts=artifacts,
            report={"status": "Model trained successfully", "type": params.model_type}
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=f"Dataset introuvable: {str(e)}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur interne: {str(e)}")

@router.get("/metrics/{model_id}", response_model=StandardResponse, summary="Obtenir les métriques")
async def get_metrics(model_id: str = Path(..., description="ID du modèle")):
    """
    Récupère les métriques de performance (Accuracy, F1, AUC, etc.) d'un modèle déjà entraîné.
    """
    try:
        metrics = MlService.get_metrics(model_id)
        
        return StandardResponse(
            meta=MetaModel(model_id=model_id),
            result=metrics,
            report={"metric_count": len(metrics)}
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Modèle introuvable")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/predict", response_model=StandardResponse, summary="Effectuer des prédictions")
async def predict(request: MlPredictRequest):
    """
    Utilise un modèle entraîné pour prédire sur de nouvelles données.
    Body:
      - meta.model_id: ID du modèle
      - data: Liste de dictionnaires (features)
    """
    try:
        model_id = request.meta.model_id
        if not model_id:
             raise HTTPException(status_code=400, detail="model_id requis dans meta")
             
        predictions = MlService.predict(model_id, request.data)
        
        return StandardResponse(
            meta=MetaModel(model_id=model_id),
            result=predictions,
            report={"predictions_count": len(predictions)}
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Fichier modèle introuvable")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction: {str(e)}")

@router.get("/model-info/{model_id}", response_model=StandardResponse, summary="Détails du modèle")
async def get_model_info(model_id: str = Path(..., description="ID du modèle")):
    """
    Retourne les hyperparamètres, la date d'entraînement et les features utilisées.
    """
    try:
        info = MlService.get_model_info(model_id)
        
        return StandardResponse(
            meta=MetaModel(model_id=model_id),
            result=info,
            report={"info_type": "metadata"}
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Modèle introuvable")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
