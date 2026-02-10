from fastapi import APIRouter, HTTPException, Path
from typing import Dict, Any

from app.models.schemas import (
    CleanFitRequest, CleanTransformRequest, StandardResponse, MetaModel
)
from app.services.clean_service import CleanService
from app.services.dataset_service import DatasetService

router = APIRouter(prefix="/clean", tags=["Clean"])

@router.get("/report/{dataset_id}", response_model=StandardResponse, summary="Rapport qualité sans transformation")
async def get_clean_report(dataset_id: str = Path(..., description="ID du dataset à analyser")):
    """
    Génère un rapport de qualité (missing values, doublons, outliers, types)
    pour un dataset donné.
    """
    try:
        report = CleanService.get_report(dataset_id)
        
        return StandardResponse(
            meta=MetaModel(dataset_id=dataset_id),
            report=report,
            result={"status": "Report generated successfully"}
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset non trouvé")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/fit", response_model=StandardResponse, summary="Apprendre un pipeline de nettoyage")
async def fit_cleaner(request: CleanFitRequest):
    """
    Apprend les statistiques nécessaires au nettoyage (moyennes, modes, seuils)
    """
    try:
        dataset_id = request.meta.dataset_id
        if not dataset_id:
             raise HTTPException(status_code=400, detail="dataset_id requis dans meta")
            
        cleaner_id, pipeline_summary = CleanService.fit(dataset_id, request.params)
        
        # On inclut aussi le rapport qualité (avant) dans la réponse comme demandé
        pre_report = CleanService.get_report(dataset_id)
        
        return StandardResponse(
            meta=MetaModel(dataset_id=dataset_id, cleaner_id=cleaner_id),
            result={
                "cleaner_id": cleaner_id,
                "pipeline_summary": pipeline_summary
            },
            report=pre_report
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset non trouvé")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/transform", response_model=StandardResponse, summary="Appliquer le pipeline de nettoyage")
async def transform_cleaner(request: CleanTransformRequest):
    """
    Applique un pipeline de nettoyage existant sur un dataset.
    """
    try:
        dataset_id = request.meta.dataset_id
        cleaner_id = request.meta.cleaner_id
        
        if not dataset_id or not cleaner_id:
             raise HTTPException(status_code=400, detail="dataset_id et cleaner_id requis dans meta")
            
        counters, processed_df = CleanService.transform(dataset_id, cleaner_id)
        
        # Sauvegarde du nouveau dataset nettoyé pour enchainer les TPs
        new_dataset_id = DatasetService.save_dataset(processed_df)

        # Conversion pour la réponse JSON (preview)
        # On ne renvoie pas tout si c'est trop gros, juste un échantillon ou count
        result_data = DatasetService.convert_to_serializable(processed_df.head(100))
        
        return StandardResponse(
            meta=MetaModel(dataset_id=dataset_id, cleaner_id=cleaner_id),
            result={
                "dataset_id": new_dataset_id, # ID du dataset nettoyé
                "processed_data": result_data, 
                "total_rows_processed": len(processed_df)
            },
            report=counters # Les compteurs de nettoyage
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset ou Cleaner non trouvé")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
