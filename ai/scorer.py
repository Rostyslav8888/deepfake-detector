import io
from PIL import Image
from ai.ml_detector import check_ml

WEIGHTS = {
    "ml_detector": 0.50,
    "fft_frequency": 0.20,
    "ela_compression": 0.20,
    "exif_metadata": 0.10,
}
THRESHOLD = 0.55
MAX_IMAGE_SIZE = 1024


def _mock_deterministic_checks() -> list[dict]:
    """Тимчасові заглушки, поки напарник не зробить справжні перевірки"""
    return [
        {"name": "exif_metadata", "score": 0.5, "weight": WEIGHTS["exif_metadata"], "details": "[MOCK] Метадані відсутні"},
        {"name": "fft_frequency", "score": 0.5, "weight": WEIGHTS["fft_frequency"], "details": "[MOCK] Спектр у межах норми"},
        {"name": "ela_compression", "score": 0.5, "weight": WEIGHTS["ela_compression"], "details": "[MOCK] Рівномірне стиснення"},
    ]


def analyze_image(image_bytes: bytes, deterministic_results: list[dict] | None = None) -> dict:
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        raise ValueError(f"Не вдалося прочитати зображення: {e}")

    image.thumbnail((MAX_IMAGE_SIZE, MAX_IMAGE_SIZE))

    det_checks = deterministic_results if deterministic_results is not None else _mock_deterministic_checks()
    ml_check = check_ml(image, weight=WEIGHTS["ml_detector"])

    all_checks = det_checks + [ml_check]

    total_weight = sum(c["weight"] for c in all_checks)
    weighted_sum = sum(c["score"] * c["weight"] for c in all_checks)
    confidence_score = round(weighted_sum / total_weight, 3) if total_weight > 0 else 0.0

    return {
        "is_fake": confidence_score >= THRESHOLD,
        "confidence_score": confidence_score,
        "threshold": THRESHOLD,
        "checks": all_checks,
    }