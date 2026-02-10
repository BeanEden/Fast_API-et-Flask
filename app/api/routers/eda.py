from fastapi import APIRouter, HTTPException, Path
from typing import Dict, Any, List

from app.models.schemas import (
    EdaGroupByRequest, EdaPlotsRequest, StandardResponse, MetaModel, EdaRequest, StandardRequest
)
from app.services.eda_service import EdaService

router = APIRouter(prefix="/eda", tags=["EDA"])

@router.post("/summary", response_model=StandardResponse, summary="Statistiques descriptives")
async def get_summary(request: StandardRequest):
    """
    Retourne les statistiques descriptives (count, mean, std, min, max, missing_rate)
    pour chaque variable du dataset.
    """
    try:
        dataset_id = request.meta.dataset_id
        if not dataset_id:
             raise HTTPException(status_code=400, detail="dataset_id requis dans meta")
            
        stats = EdaService.get_summary(dataset_id)
        
        return StandardResponse(
            meta=MetaModel(dataset_id=dataset_id),
            result=stats,
            report={"variables_count": len(stats)}
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset non trouvé")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/groupby", response_model=StandardResponse, summary="Agrégation de données")
async def get_groupby(request: EdaGroupByRequest):
    """
    Effectue une opération groupby sur le dataset.
    Params: by (colonnes de regroupement), metrics (dictionnaire {col: [fostions]})
    """
    try:
        dataset_id = request.meta.dataset_id
        if not dataset_id:
             raise HTTPException(status_code=400, detail="dataset_id requis dans meta")
            
        params = request.params
        grouped_data = EdaService.get_groupby(dataset_id, params.by, params.metrics)
        
        return StandardResponse(
            meta=MetaModel(dataset_id=dataset_id),
            result=grouped_data,
            report={"rows_returned": len(grouped_data)}
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset non trouvé")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/correlation", response_model=StandardResponse, summary="Analyse de corrélation")
async def get_correlation(request: StandardRequest):
    """
    Retourne la matrice de corrélation de Pearson et les paires les plus corrélées.
    """
    try:
        dataset_id = request.meta.dataset_id
        if not dataset_id:
             raise HTTPException(status_code=400, detail="dataset_id requis dans meta")
            
        corr_data = EdaService.get_correlation(dataset_id)
        
        return StandardResponse(
            meta=MetaModel(dataset_id=dataset_id),
            result=corr_data,
            report={"top_pairs_count": len(corr_data.get("top_pairs", []))}
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset non trouvé")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/plots", response_model=StandardResponse, summary="Génération de graphiques")
async def get_plots(request: EdaPlotsRequest):
    """
    Génère des artéfacts graphiques (JSON Plotly) pour l'analyse visuelle.
    - Histogrammes
    - Boxplots par segment
    - Barplots (catégoriels)
    """
    try:
        dataset_id = request.meta.dataset_id
        if not dataset_id:
             raise HTTPException(status_code=400, detail="dataset_id requis dans meta")
            
        artifacts = EdaService.get_plots(dataset_id, request.params)
        
        return StandardResponse(
            meta=MetaModel(dataset_id=dataset_id),
            result={"message": "Graphs generated successfully"},
            artifacts=artifacts # Les graphiques sont retournés ici comme demandé
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset non trouvé")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
