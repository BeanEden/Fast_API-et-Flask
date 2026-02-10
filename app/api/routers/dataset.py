from fastapi import APIRouter, HTTPException
from typing import Dict, Any

from app.models.schemas import (
    GenerateRequest, StandardResponse, MetaModel, GenerateParams
)
from app.services.dataset_service import DatasetService

router = APIRouter(prefix="/dataset", tags=["Dataset"])

@router.post("/generate", response_model=StandardResponse, summary="Générer un dataset synthétique")
async def generate_dataset(request: GenerateRequest):
    """
    Génère un dataset selon la phase spécifiée (clean, eda, etc.)
    avec des défauts contrôlés (missing values, doublons, types cassés).
    """
    try:
        params: GenerateParams = request.params
        
        # Appel au service
        dataset_id, df = DatasetService.generate_dataset(
            phase=params.phase,
            seed=params.seed,
            n=params.n
        )
        
        # Construction de la réponse standard
        # Justification : On retourne un échantillon pour validation visuelle rapide
        sample = DatasetService.convert_to_serializable(df.head(20))
        columns = list(df.columns)
        
        return StandardResponse(
            meta=MetaModel(dataset_id=dataset_id, schema_version="1.0"),
            result={
                "dataset_id": dataset_id,
                "columns": columns,
                "sample": sample
            },
            report={"rows": len(df), "columns_count": len(columns)},
            params=request.params.dict()
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur interne: {str(e)}")
