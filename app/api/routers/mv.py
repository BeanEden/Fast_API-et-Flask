from fastapi import APIRouter, HTTPException, Path
from typing import Dict, Any

from app.models.schemas import (
    PcaRequest, KMeansRequest, StandardResponse, MetaModel, StandardRequest
)
from app.services.mv_service import MultivariateService

router = APIRouter(prefix="/mv", tags=["Multivariate"])

@router.post("/pca/fit_transform", response_model=StandardResponse, summary="Analyse en Composantes Principales")
async def pca_fit_transform(request: PcaRequest):
    """
    Réalise une ACP pour réduire la dimensionnalité et explorer la variance.
    Retourne la projection, la variance expliquée et les loadings.
    """
    try:
        dataset_id = request.meta.dataset_id
        if not dataset_id:
             raise HTTPException(status_code=400, detail="dataset_id requis dans meta")
            
        params = request.params
        model_id, result = MultivariateService.fit_transform_pca(
            dataset_id, 
            n_components=params.n_components, 
            scale=params.scale
        )
        
        return StandardResponse(
            meta=MetaModel(dataset_id=dataset_id, model_id=model_id),
            result=result,
            report={
                "explained_variance_total": f"{result['total_variance_explained']:.2%}"
            }
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset non trouvé")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/cluster/kmeans", response_model=StandardResponse, summary="Clustering K-Means")
async def kmeans_fit_predict(request: KMeansRequest):
    """
    Applique l'algorithme K-Means pour segmenter les données.
    Retourne les labels, les centroids et le score silhouette.
    """
    try:
        dataset_id = request.meta.dataset_id
        if not dataset_id:
             raise HTTPException(status_code=400, detail="dataset_id requis dans meta")
            
        params = request.params
        model_id, result = MultivariateService.fit_predict_kmeans(
            dataset_id, 
            k=params.k, 
            scale=params.scale
        )
        
        return StandardResponse(
            meta=MetaModel(dataset_id=dataset_id, model_id=model_id),
            result=result,
            report={
                "silhouette_score": round(result['silhouette_score'], 3),
                "clusters_found": result['k']
            }
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset non trouvé")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/report/{dataset_id}", response_model=StandardResponse, summary="Rapport d'analyse multivariée")
async def get_mv_report(dataset_id: str = Path(..., description="ID du dataset")):
    """
    Fournit un mini-rapport sur la faisabilité/pertinence des analyses multivariées
    (détection de colinéarité, dimensions).
    """
    try:
        report = MultivariateService.get_report(dataset_id)
        
        return StandardResponse(
            meta=MetaModel(dataset_id=dataset_id),
            report=report,
            result={"status": "Analysis complete"}
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset non trouvé")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
