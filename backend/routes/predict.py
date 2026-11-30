

import base64

from fastapi import APIRouter, UploadFile, File, HTTPException

from backend.services.inference import (
    inference_service,
    ModelUnavailableError,
)
from computer_vision.pipeline import encode_png


router = APIRouter()


@router.post("/predict")
async def predict_image(file: UploadFile = File(...)):

    # 1. Check uploaded file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must be an image."
        )

    # 2. Read image bytes
    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    # 3. Run image analysis
    try:
        result = inference_service.analyze_image(image_bytes)

    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid image: {exc}"
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during image analysis."
        )

    # 4. Encode mask and overlay as Base64 PNG
    mask_base64 = None
    overlay_base64 = None

    if result.mask is not None:
        mask_base64 = base64.b64encode(
            encode_png(result.mask)
        ).decode("utf-8")

    if result.overlay is not None:
        overlay_base64 = base64.b64encode(
            encode_png(result.overlay)
        ).decode("utf-8")

    # 5. Return analysis results
    return {
        "filename": file.filename,
        "analysis": result.to_dict(),
        "mask_base64": mask_base64,
        "overlay_base64": overlay_base64,
    }
