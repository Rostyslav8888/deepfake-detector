import base64
import io
from PIL import Image, ImageChops, ImageEnhance
from ai.ml_detector import check_ml
from deterministic import check_exif, check_ela, check_fft

WEIGHTS = {
    "ml_detector": 0.50,
    "fft_frequency": 0.20,
    "ela_compression": 0.20,
    "exif_metadata": 0.10,
}
THRESHOLD = 0.55
MAX_IMAGE_SIZE = 1024


def _build_ela_heatmap(image: Image.Image) -> str:
    """Генерує контрастну теплову карту ELA у форматі base64 PNG для фронтенду"""
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")

    diff = ImageChops.difference(image, resaved)
    extrema = diff.getextrema()
    max_diff = max(ex[1] for ex in extrema) or 1
    heatmap = ImageEnhance.Brightness(diff).enhance(255.0 / max_diff)

    out = io.BytesIO()
    heatmap.save(out, format="PNG")
    encoded = base64.b64encode(out.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def analyze_image(image_bytes: bytes, deterministic_results: list[dict] | None = None) -> dict:
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        raise ValueError(f"Не вдалося прочитати зображення: {e}")

    image.thumbnail((MAX_IMAGE_SIZE, MAX_IMAGE_SIZE))

    if deterministic_results is not None:
        det_checks = deterministic_results
    else:
        raw_checks = [
            check_exif(image_bytes),
            check_ela(image_bytes),
            check_fft(image_bytes),
        ]
        # Додаємо ваги до результатів з deterministic.py
        det_checks = [
            {**c, "weight": WEIGHTS.get(c["name"], 0.15)}
            for c in raw_checks
        ]

    ml_check = check_ml(image, weight=WEIGHTS["ml_detector"])
    all_checks = det_checks + [ml_check]

    total_weight = sum(c["weight"] for c in all_checks)
    weighted_sum = sum(c["score"] * c["weight"] for c in all_checks)
    confidence_score = round(weighted_sum / total_weight, 3) if total_weight > 0 else 0.0

    # Якщо нейромережа впевнена на 90%+, витягуємо вердикт вище порогу
    if ml_check["score"] >= 0.90 and confidence_score < THRESHOLD:
        confidence_score = round((confidence_score + ml_check["score"]) / 2, 3)

    return {
        "is_fake": confidence_score >= THRESHOLD,
        "confidence_score": confidence_score,
        "threshold": THRESHOLD,
        "ela_heatmap_base64": _build_ela_heatmap(image),
        "checks": all_checks,
    }