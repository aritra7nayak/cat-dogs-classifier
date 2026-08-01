"""FastAPI inference service for Cats vs Dogs.

Endpoints:
    GET  /health   -> liveness/readiness check + whether model is loaded
    POST /predict  -> accepts an image file, returns label + probabilities
    GET  /metrics  -> Prometheus metrics (request count, latency)
    GET  /         -> basic info

Also does structured request/response logging (excluding raw image bytes) and
tracks in-app counters for request count and latency.
"""
from __future__ import annotations

import logging
import os
import time

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

from src.inference import Predictor

# ---------------------------------------------------------------- logging ----
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("inference-service")

# ------------------------------------------------------------- prometheus ----
REQUEST_COUNT = Counter(
    "prediction_requests_total", "Total prediction requests", ["endpoint", "status"]
)
REQUEST_LATENCY = Histogram(
    "prediction_latency_seconds", "Prediction request latency (seconds)"
)

# --------------------------------------------------------------- app init ----
MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pt")
METADATA_PATH = os.getenv("METADATA_PATH", "models/metadata.json")

app = FastAPI(title="Cats vs Dogs Classifier", version="1.0.0")

# Simple in-app counters (in addition to Prometheus) for M5 monitoring.
STATE = {"request_count": 0, "total_latency": 0.0, "errors": 0}

predictor: Predictor | None = None


@app.on_event("startup")
def load_model():
    global predictor
    try:
        predictor = Predictor(MODEL_PATH, METADATA_PATH)
        logger.info("Model loaded from %s (classes=%s)",
                    MODEL_PATH, predictor.class_names)
    except Exception as exc:  # pragma: no cover
        logger.error("Failed to load model: %s", exc)
        predictor = None


@app.get("/")
def root():
    return {
        "service": "cats-vs-dogs-classifier",
        "endpoints": ["/health", "/predict", "/metrics"],
        "model_loaded": predictor is not None,
    }


@app.get("/health")
def health():
    """Liveness + readiness. Returns 200 always for liveness; the payload
    reports whether the model is ready for predictions."""
    return {
        "status": "ok",
        "model_loaded": predictor is not None,
        "requests_served": STATE["request_count"],
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if predictor is None:
        REQUEST_COUNT.labels("/predict", "error").inc()
        raise HTTPException(status_code=503, detail="Model not loaded")

    if file.content_type is None or not file.content_type.startswith("image/"):
        REQUEST_COUNT.labels("/predict", "bad_request").inc()
        raise HTTPException(status_code=400, detail="Uploaded file must be an image")

    start = time.time()
    try:
        image_bytes = await file.read()
        result = predictor.predict(image_bytes)
        latency = time.time() - start

        # In-app counters
        STATE["request_count"] += 1
        STATE["total_latency"] += latency

        # Prometheus
        REQUEST_COUNT.labels("/predict", "success").inc()
        REQUEST_LATENCY.observe(latency)

        # Structured log (no raw image data)
        logger.info(
            "prediction filename=%s label=%s confidence=%.4f latency_ms=%.1f",
            file.filename, result["label"], result["confidence"], latency * 1000,
        )
        result["latency_ms"] = round(latency * 1000, 2)
        result["model_version"] = "1.1.1"
        return JSONResponse(result)
    except HTTPException:
        raise
    except Exception as exc:
        STATE["errors"] += 1
        REQUEST_COUNT.labels("/predict", "error").inc()
        logger.exception("Prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail="Prediction failed")


@app.get("/metrics")
def metrics():
    """Prometheus scrape endpoint."""
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/stats")
def stats():
    """Human-readable in-app counters (avg latency, request count)."""
    count = STATE["request_count"]
    avg = (STATE["total_latency"] / count) if count else 0.0
    return {
        "request_count": count,
        "errors": STATE["errors"],
        "avg_latency_ms": round(avg * 1000, 2),
    }
