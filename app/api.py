import os
import time
import json
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from src.prediction import predict_image, reload_model
from src.preprocessing import extract_and_organize_zip
from src.model import retrain_existing_model, MODEL_PATH, METRICS_PATH

app = FastAPI(
    title="Bean Leaf Disease MLOps API",
    description="Image Classification, Continuous Retraining, and Health Monitoring API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

START_TIME = time.time()


def format_uptime(seconds: float) -> str:
    mins, secs = divmod(int(seconds), 60)
    hours, mins = divmod(mins, 60)
    return f"{hours:02d}h {mins:02d}m {secs:02d}s"


@app.get("/health")
def health_check():
    uptime_seconds = round(time.time() - START_TIME, 2)
    model_loaded = os.path.exists(MODEL_PATH)

    latest_metrics = {}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            latest_metrics = json.load(f)

    return {
        "status": "online",
        "model_ready": model_loaded,
        "model_path": MODEL_PATH,
        "uptime_seconds": uptime_seconds,
        "uptime_formatted": format_uptime(uptime_seconds),
        "latest_metrics": latest_metrics,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    image_bytes = await file.read()
    start_inf = time.time()
    result = predict_image(image_bytes)
    latency_ms = round((time.time() - start_inf) * 1000, 2)

    return {
        "filename": file.filename,
        "prediction": result["predicted_class"],
        "confidence": result["confidence"],
        "probabilities": result["probabilities"],
        "inference_time_ms": latency_ms,
    }


@app.post("/upload-retrain")
async def upload_and_retrain(file: UploadFile = File(...), epochs: int = 5):
    if not file.filename.endswith(".zip"):
        raise HTTPException(status_code=400, detail="Uploaded dataset must be a .zip archive.")

    try:
        zip_bytes = await file.read()
        extract_dir = extract_and_organize_zip(zip_bytes, extract_dir="data/retrain_db")
        new_metrics = retrain_existing_model(data_dir=extract_dir, epochs=epochs)
        reload_model()
        return {
            "status": "retraining_complete",
            "epochs_trained": epochs,
            "new_metrics": new_metrics,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retraining failed: {str(e)}")
