
from fastapi import FastAPI
from backend.routes.predict import router as predict_router
app = FastAPI(
    title="ThyroVision AI API",
    description="Backend API for thyroid ultrasound analysis",
    version="1.0.0"
)

app.include_router(predict_router)
@app.get("/")
def root():
    return {
        "status": "running",
        "message": "ThyroVision AI API is working"
    }
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "ThyroVision AI Backend"
    }
