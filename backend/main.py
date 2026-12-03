
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.pipeline import InferencePipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
LOGGER = logging.getLogger("cell-detection.backend")

# Get the main project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Frontend directory
FRONTEND_DIR = BASE_DIR / "frontend"

# Create FastAPI application
app = FastAPI(
    title="Cell Detection From Scratch",
    description="Mitotic & Precancerous Cell Localization",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost",
        "http://localhost:8000",
        "http://127.0.0.1",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Connect frontend files
app.mount(
    "/static",
    StaticFiles(directory=str(FRONTEND_DIR)),
    name="static"
)

pipeline: Optional[InferencePipeline] = None


@app.on_event("startup")
async def startup_models():
    global pipeline
    LOGGER.info("Initializing inference pipeline")
    try:
        pipeline = InferencePipeline(base_dir=BASE_DIR)
    except Exception as exc:
        LOGGER.exception("Inference pipeline initialization failed")
        pipeline = None
        LOGGER.error("Startup will continue, but inference is unavailable: %s", exc)


# Display frontend
@app.get("/")
async def home():
    return FileResponse(FRONTEND_DIR / "index.html")


# Check backend status
@app.get("/api/health")
async def health():
    return {
        "status": "online",
        "project": "Cell Detection From Scratch",
        "backend": "FastAPI",
        "message": "Backend is running",
        "inference_available": bool(pipeline is not None and pipeline.status_payload()["ready"]),
    }


@app.get("/api/models/status")
async def model_status():
    if pipeline is None:
        return {
            "device": "unavailable",
            "cuda_available": False,
            "denoiser": {"loaded": False, "path": None, "error": "pipeline initialization failed"},
            "unet": {"loaded": False, "path": None, "error": "pipeline initialization failed"},
            "classifier": {"loaded": False, "path": None, "error": "pipeline initialization failed"},
            "ready": False,
        }
    return pipeline.status_payload()


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    task: str = Form("mitosis"),
    use_denoiser: bool = Form(True),
    include_gradcam: bool = Form(True),
    conf_threshold: float = Form(0.50),
    use_tta: bool = Form(True),
):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Inference pipeline is unavailable")

    if not file.filename:
        raise HTTPException(status_code=400, detail="No uploaded filename")

    allowed_types = {"image/jpeg", "image/png", "image/tiff", "image/x-tiff"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported content type: {file.content_type or 'unknown'}",
        )

    try:
        upload_bytes = await file.read(12 * 1024 * 1024)
        if len(upload_bytes) >= 12 * 1024 * 1024:
            extra = await file.read(1)
            if extra:
                raise HTTPException(status_code=413, detail="Uploaded image exceeds 12 MB")

        if not upload_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        return pipeline.predict(
            upload_bytes=upload_bytes,
            task=task,
            use_denoiser=use_denoiser,
            include_gradcam=include_gradcam,
            conf_threshold=conf_threshold,
            use_tta=use_tta,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        LOGGER.warning("Invalid prediction request: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        LOGGER.error("Prediction unavailable: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("Unexpected prediction failure")
        raise HTTPException(status_code=500, detail="Unexpected inference error") from exc
