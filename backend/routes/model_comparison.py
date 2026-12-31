
from fastapi import APIRouter, HTTPException

from backend.services.model_comparison import (
    model_comparison_service,
    ModelComparisonError,
)


router = APIRouter(
    prefix="/research",
    tags=["Model Comparison"],
)


@router.get("/model-comparison")
def get_model_comparison():

    try:
        return model_comparison_service.get_comparison()

    except ModelComparisonError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Failed to load model comparison data.",
        ) from exc
