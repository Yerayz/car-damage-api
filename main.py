"""
Minimal FastAPI wrapper around a pretrained YOLO car-damage detection model.
Used for testing Render's free tier hosting limits (RAM, CPU, cold starts).
"""

import io
import time

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

app = FastAPI(title="Car Damage Detection API")

# Model is loaded once at startup, not per-request.
# This is intentional: loading YOLO on every request would blow past
# Render's free tier RAM/CPU budget almost immediately.
MODEL = None


@app.on_event("startup")
def load_model():
    global MODEL
    model_path = hf_hub_download(
        repo_id="vineetsarpal/yolov11n-car-damage",
        filename="best.pt",
    )
    MODEL = YOLO(model_path)


@app.get("/health")
def health():
    """Used by an uptime pinger (e.g. UptimeRobot) to keep the service awake."""
    return {"status": "ok", "model_loaded": MODEL is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    start = time.time()

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Resize to keep memory/CPU cost predictable on a 512MB / 0.1vCPU instance.
    max_dim = 640
    image.thumbnail((max_dim, max_dim))

    results = MODEL.predict(image, verbose=False)
    r = results[0]

    detections = []
    for box in r.boxes:
        detections.append({
            "label": r.names[int(box.cls[0])],
            "confidence": round(float(box.conf[0]), 4),
            "bbox": [round(x, 2) for x in box.xyxy[0].tolist()],
        })

    elapsed = round(time.time() - start, 3)

    return JSONResponse({
        "detections": detections,
        "count": len(detections),
        "inference_seconds": elapsed,
    })
