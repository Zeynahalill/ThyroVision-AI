
from fastapi import APIRouter, UploadFile, File, HTTPException, Form
import asyncio
import json

from fastapi.responses import StreamingResponse
from backend.services.xai_service import xai_service
from backend.services.layer_monitor import (
    layer_monitor_service,
    LayerMonitorError,
    MODEL_ARCHITECTURES,
)
from backend.services.model_catalog import (
    get_model_catalog,
    ModelCatalogError,
)


router = APIRouter(prefix="/research", tags=["Research"])


# --------------------------------------------------
# Model Explorer - Model Catalog
# --------------------------------------------------

@router.get("/models")
def get_research_models():
    try:
        return {
            "models": get_model_catalog()
        }

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="One or more model checkpoints are unavailable.",
        )

    except ModelCatalogError:
        raise HTTPException(
            status_code=500,
            detail="Could not load research model catalog.",
        )


# --------------------------------------------------
# Layer Explorer - Layer Monitor
# --------------------------------------------------

@router.post("/layer-monitor")
async def monitor_model_layers(
    file: UploadFile = File(...),
    model_name: str = Form("baseline_unet_v1"),
):
    # 1. Validate model name
    if model_name not in MODEL_ARCHITECTURES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported research model: {model_name}",
        )

    # 2. Validate uploaded image
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must be an image.",
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty.",
        )

    # 3. Run layer monitoring
    try:
        result = layer_monitor_service.run(
            image_bytes=image_bytes,
            model_name=model_name,
        )

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="The selected model checkpoint is unavailable.",
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except LayerMonitorError:
        raise HTTPException(
            status_code=500,
            detail="Layer monitoring could not be completed.",
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during layer monitoring.",
        )

    # 4. Return research visualization data
    return {
        "model_name": result["model_name"],
        "architecture": result["architecture"],
        "device": result["device"],
        "input_shape": result["input_shape"],
        "original_image_size": result["original_image_size"],
        "layers": result["layers"],
        "layer_count": result["layer_count"],
        "output_shape": result["output_shape"],
        "prediction_mask_base64": result["prediction_mask_base64"],
        "probability_map_base64": result["probability_map_base64"],
        "disclaimer": result["disclaimer"],
    }

# --------------------------------------------------
# Layer Explorer - Live Layer Streaming (SSE)
# --------------------------------------------------

@router.post("/layer-monitor/stream")
async def stream_model_layers(
    file: UploadFile = File(...),
    model_name: str = Form("baseline_unet_v1"),
):
    if model_name not in MODEL_ARCHITECTURES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported research model: {model_name}",
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must be an image.",
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty.",
        )

    async def event_generator():
        queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def on_layer(layer_event: dict):
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {
                    "event": "layer",
                    "data": layer_event,
                },
            )

        def run_analysis():
            try:
                result = layer_monitor_service.run(
                    image_bytes=image_bytes,
                    model_name=model_name,
                    on_layer=on_layer,
                )

                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {
                        "event": "complete",
                        "data": {
                            "model_name": result["model_name"],
                            "architecture": result["architecture"],
                            "device": result["device"],
                            "input_shape": result["input_shape"],
                            "original_image_size": result["original_image_size"],
                            "layer_count": result["layer_count"],
                            "output_shape": result["output_shape"],
                            "prediction_mask_base64": result["prediction_mask_base64"],
                            "probability_map_base64": result["probability_map_base64"],
                            "disclaimer": result["disclaimer"],
                        },
                    },
                )

            except Exception:
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {
                        "event": "error",
                        "data": {
                            "message": "Layer streaming analysis failed."
                        },
                    },
                )

            finally:
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    None,
                )

        async def stream():
            task = asyncio.create_task(
                asyncio.to_thread(run_analysis)
            )

            try:
                while True:
                    item = await queue.get()

                    if item is None:
                        break

                    yield (
                        f"event: {item['event']}\n"
                        f"data: {json.dumps(item['data'])}\n\n"
                    )

            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return await event_generator()


# --------------------------------------------------
# XAI Explorer - Grad-CAM
# --------------------------------------------------

@router.post("/xai")
async def explain_model_prediction(
    file: UploadFile = File(...),
    model_name: str = Form("baseline_unet_v1"),
):
    if model_name not in MODEL_ARCHITECTURES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported research model: {model_name}",
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must be an image.",
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty.",
        )

    try:
        return xai_service.run(
            image_bytes=image_bytes,
            model_name=model_name,
        )

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="The selected model checkpoint is unavailable.",
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Grad-CAM analysis could not be completed.",
        )

