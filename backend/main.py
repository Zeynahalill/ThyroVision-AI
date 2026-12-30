
from fastapi import FastAPI
from backend.routes.voice import router as voice_router
from fastapi.middleware.cors import CORSMiddleware
from backend.routes.training import router as training_router
from backend.routes.predict import router as predict_router
from backend.routes.research import router as research_router
from backend.routes.model_comparison import router as model_comparison_router
app = FastAPI(
    title="ThyroVision AI API",
    description="Backend API for thyroid ultrasound analysis",
    version="1.0.0"
)

# Allow the React frontend to communicate with the backend
app.add_middleware(
CORSMiddleware,
allow_origins=[
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
],

    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict_router)
app.include_router(research_router)
app.include_router(training_router)
app.include_router(model_comparison_router)
app.include_router(voice_router)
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
