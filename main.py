import os
import logging
from typing import Dict, Any
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

# Load environment variables
load_dotenv()

from preprocessing import validate_and_decode_image
from inference import engine, MODEL_FILENAME, MODEL_INFO
from gradcam import render_overlay_data_uri

# Configure clean logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fundus_ai")

app = FastAPI(
    title="FUNDUS AI Backend",
    description="Research & Educational API for 5-Class Diabetic Retinopathy Classification",
    version="2.0.0",
)

# CORS Configuration
frontend_origins_raw = os.getenv(
    "FRONTEND_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
)
allowed_origins = [origin.strip() for origin in frontend_origins_raw.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins if allowed_origins else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MANDATORY_DISCLAIMER = (
    "This AI result is for research and educational purposes only and is not a clinical diagnosis. "
    "Please consult a qualified eye-care professional for medical evaluation."
)


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Reports operational status and model availability."""
    engine.reload_if_needed()

    if engine.is_loaded:
        return {
            "status": "ok",
            "service": "FUNDUS AI",
            "models_loaded": True,
            "model": MODEL_INFO,
        }
    return {
        "status": "degraded",
        "service": "FUNDUS AI",
        "models_loaded": False,
        "message": engine.load_error or "Model not loaded",
    }


@app.post("/predict")
def predict_dr(file: UploadFile = File(...)):
    """
    Predicts the Diabetic Retinopathy grade from an uploaded fundus image.

    Pipeline:
    1. Safe in-memory validation of the image file (type, size, integrity).
    2. Training-identical preprocessing: fundus crop, pad, Ben Graham filter, 300x300, ImageNet normalisation.
    3. EfficientNet-B3 inference -> 5-class probabilities (argmax grade).
    4. Screening referral from the expected grade with validation-tuned thresholds (refer if >= Moderate).
    5. Grad-CAM++ heatmap on the last convolutional block.

    Declared as a plain `def` so FastAPI runs it in a worker thread and the CPU-bound
    model never blocks the event loop.
    """
    if not engine.is_loaded and not engine.reload_if_needed():
        logger.warning("Predict requested but the model is not loaded.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Required model weights are missing. Please place '{MODEL_FILENAME}' in 'backend/models/'.",
        )

    try:
        file_bytes = file.file.read()
    except Exception as e:
        logger.error(f"Failed to read uploaded file: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to read the uploaded image stream.",
        )

    pil_image = validate_and_decode_image(file, file_bytes)
    del file_bytes  # keep peak memory low on small servers

    try:
        result = engine.analyze(pil_image, with_cam=True)
    except Exception as e:
        logger.error(f"Inference error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while running the AI model. Please try again with a valid retinal fundus image.",
        )

    gradcam_data_uri = None
    if result["_cam"] is not None:
        try:
            gradcam_data_uri = render_overlay_data_uri(result["_display"], result["_cam"], result["_mask"])
        except Exception as e:
            logger.warning(f"Grad-CAM++ rendering failed: {str(e)}")

    return {
        "predicted_class": result["predicted_class"],
        "grade": result["grade"],
        "confidence": result["confidence"],
        "class_probabilities": result["class_probabilities"],
        "screening": result["screening"],
        "gradcam": gradcam_data_uri,
        "model": MODEL_INFO["name"],
        "disclaimer": MANDATORY_DISCLAIMER,
    }


@app.exception_handler(HTTPException)
async def custom_http_exception_handler(request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
    )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc: Exception):
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An unexpected server error occurred. Please verify your input or check server logs."
        },
    )


# Serve the built React frontend from the same server (production / Docker / Hugging Face Space).
# Mounted last so /health, /predict and /docs keep priority.
FRONTEND_DIST = os.getenv("FRONTEND_DIST", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend", "dist"))
if os.path.isdir(FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
    logger.info(f"Serving frontend from {FRONTEND_DIST}")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "127.0.0.1")
    uvicorn.run("main:app", host=host, port=port, reload=True)
