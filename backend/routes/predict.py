
from fastapi import APIRouter, UploadFile, File, HTTPException

router = APIRouter()


@router.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must be an image"
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty"
        )

    return {
        "filename": file.filename,
        "content_type": file.content_type,
        "size_bytes": len(image_bytes),
        "message": "Image received successfully"
    }
