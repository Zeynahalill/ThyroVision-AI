
from fastapi import APIRouter, HTTPException

from backend.services.training_monitor import (
    TrainingMonitorError,
    training_monitor_service,
)

router = APIRouter(
    prefix="/research",
    tags=["Research Training Monitor"],
)


@router.get("/training-history/{model_name}")
def get_training_history(model_name: str):
    try:
        return training_monitor_service.get_history(model_name)

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except TrainingMonitorError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc
