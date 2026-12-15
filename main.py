import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from ai.ml_detector import get_classifier
from ai.scorer import analyze_image


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_classifier()
    yield


app = FastAPI(
    title="Deepfake & Manipulation Detection API",
    description="Гібридний сервіс верифікації зображень (EXIF + ELA + FFT + SDXL-detector)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Підключаємо роздачу прикладів фото (/static/samples/...)
app.mount("/static", StaticFiles(directory="static"), name="static")

NAME_MAP = {
    "exif_metadata": "exif",
    "ela_compression": "ela",
    "fft_frequency": "fft",
    "ml_detector": "ml",
}


@app.get("/")
def serve_frontend():
    return FileResponse("index.html")


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": True}


@app.post("/api/v1/analyze")
@app.post("/analyze")
async def analyze_endpoint(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Потрібно завантажити файл зображення (JPG, PNG, WEBP)")

    image_bytes = await file.read()
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Файл більший за 10 МБ.")

    start_time = time.perf_counter()
    try:
        result = analyze_image(image_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Помилка обробки зображення: {e}")

    # Приводимо імена метрик до формату, який очікує index.html (exif, ela, fft, ml)
    formatted_checks = [
        {**c, "name": NAME_MAP.get(c["name"], c["name"])}
        for c in result["checks"]
    ]

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)

    return {
        "filename": file.filename,
        "processing_time_ms": elapsed_ms,
        **result,
        "checks": formatted_checks,
    }