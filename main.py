import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ai.ml_detector import get_classifier
from ai.scorer import analyze_image


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Прогріваємо ML-модель при старті сервера, щоб перший запит користувача не чекав 3 секунди
    get_classifier()
    yield


app = FastAPI(
    title="Deepfake & Manipulation Detection API",
    description="Гібридний сервіс верифікації зображень (EXIF + ELA + FFT + SDXL-detector)",
    version="1.0.0",
    lifespan=lifespan,
)

# Дозволяємо запити з будь-якого фронтенду (React / Next.js / Vue)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": True}


@app.post("/analyze")
async def analyze_endpoint(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Потрібно завантажити файл зображення (JPG, PNG, WEBP)")

    image_bytes = await file.read()
    if len(image_bytes) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Файл занадто великий (максимум 15 МБ)")

    start_time = time.perf_counter()
    try:
        result = analyze_image(image_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Помилка обробки зображення: {e}")

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)

    return {
        "filename": file.filename,
        "processing_time_ms": elapsed_ms,
        **result,
    }